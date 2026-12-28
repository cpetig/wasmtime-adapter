//! Arm32 Instruction Set Architecture.

use crate::dominator_tree::DominatorTree;
use crate::flowgraph::ControlFlowGraph;
use crate::ir::{self, Function, Type};
use crate::isa::arm32::settings as arm32_settings;
use crate::isa::{
    Builder as IsaBuilder, CallConv, FunctionAlignment, IsaFlagsHashKey, OwnedTargetIsa, TargetIsa,
};
use crate::loop_analysis::LoopAnalysis;
use crate::machinst::CompiledCode;
use crate::machinst::{
    CompiledCodeStencil, MachInst, MachTextSectionBuilder, Reg, SigSet, TextSectionBuilder, VCode,
    compile,
};
use crate::result::CodegenResult;
use crate::settings::{self as shared_settings, Configurable, Flags};
use alloc::string::String;
use alloc::{boxed::Box, vec::Vec};
use core::fmt;
use cranelift_assembler_arm32 as asm;
use cranelift_control::ControlPlane;
use target_lexicon::{Architecture, ArmArchitecture, Triple};

mod abi;
mod expand;
pub(crate) mod inst;
mod lower;
mod settings;
mod soft_float;

use self::inst::EmitInfo;

/// An arm32 backend.
pub struct Arm32Backend {
    triple: Triple,
    flags: shared_settings::Flags,
    isa_flags: arm32_settings::Flags,
    /// The instruction set being emitted: Thumb-2 if the `thumb_mode` flag is
    /// set (which `thumb*` triples imply), else A32.
    mode: asm::Mode,
    /// Whether the hardware integer divide is available: the `has_idiv`
    /// setting, or implied by an M-profile / ARMv8 triple.
    has_idiv: bool,
    /// Whether the ARMv6 SIMD / DSP instructions (`uadd8`, `sel`, `smuad`,
    /// ...) are available: everywhere except plain ARMv7-M / ARMv8-M
    /// Baseline (Cortex-M3/M23).
    has_dsp: bool,
}

impl Arm32Backend {
    /// Create a new arm32 backend with the given (shared) flags.
    pub fn new_with_flags(
        triple: Triple,
        flags: shared_settings::Flags,
        isa_flags: arm32_settings::Flags,
    ) -> Arm32Backend {
        let has_idiv = isa_flags.has_idiv()
            || matches!(
                triple.architecture,
                Architecture::Arm(
                    ArmArchitecture::Armv7m
                        | ArmArchitecture::Armv7ve
                        | ArmArchitecture::Armv8
                        | ArmArchitecture::Armv8a
                        | ArmArchitecture::Armv8_1a
                        | ArmArchitecture::Armv8_2a
                        | ArmArchitecture::Armv8_3a
                        | ArmArchitecture::Armv8_4a
                        | ArmArchitecture::Armv8_5a
                        | ArmArchitecture::Armv8mBase
                        | ArmArchitecture::Armv8mMain
                        | ArmArchitecture::Armv8r
                        | ArmArchitecture::Thumbv7em
                        | ArmArchitecture::Thumbv7m
                        | ArmArchitecture::Thumbv8mBase
                        | ArmArchitecture::Thumbv8mMain
                )
            );
        let has_dsp = !matches!(
            triple.architecture,
            Architecture::Arm(
                ArmArchitecture::Armv7m
                    | ArmArchitecture::Thumbv7m
                    | ArmArchitecture::Armv8mBase
                    | ArmArchitecture::Thumbv8mBase
            )
        );
        let mode = if isa_flags.thumb_mode() {
            asm::Mode::T32
        } else {
            asm::Mode::A32
        };
        Arm32Backend {
            triple,
            flags,
            isa_flags,
            mode,
            has_idiv,
            has_dsp,
        }
    }

    /// Whether the hardware `sdiv`/`udiv` instructions may be used.
    pub(crate) fn has_idiv(&self) -> bool {
        self.has_idiv
    }

    /// Whether `ldrexd` and `strexd` may be used: not on M-profile cores.
    pub(crate) fn has_ldrexd(&self) -> bool {
        !matches!(
            self.triple.architecture,
            Architecture::Arm(
                ArmArchitecture::Armv7m
                    | ArmArchitecture::Armv8mBase
                    | ArmArchitecture::Armv8mMain
                    | ArmArchitecture::Thumbv7em
                    | ArmArchitecture::Thumbv7m
                    | ArmArchitecture::Thumbv8mBase
                    | ArmArchitecture::Thumbv8mMain
            )
        )
    }

    /// Whether the ARMv6 SIMD (DSP) instructions may be used.
    pub(crate) fn has_dsp(&self) -> bool {
        self.has_dsp
    }

    /// Whether NEON instructions may be used.
    pub(crate) fn has_neon(&self) -> bool {
        self.isa_flags.has_neon() && !self.isa_flags.soft_float()
    }

    /// Whether code is emitted as Thumb-2 (code addresses then carry the
    /// interworking bit 0 when used as branch targets).
    pub(crate) fn is_thumb(&self) -> bool {
        !matches!(self.mode, asm::Mode::A32)
    }

    /// Whether double-precision data-processing instructions may be used.
    pub(crate) fn has_fp64(&self) -> bool {
        self.isa_flags.has_fp64()
    }

    /// The instruction set this backend emits.
    pub(crate) fn mode(&self) -> asm::Mode {
        self.mode
    }

    /// Lower to VCode, register-allocate, compute block layout and finalize
    /// branches. The result is ready for binary emission.
    fn compile_vcode(
        &self,
        func: &Function,
        domtree: &DominatorTree,
        loop_analysis: &LoopAnalysis,
        regalloc_ctx: &mut regalloc2::Ctx,
        ctrl_plane: &mut ControlPlane,
    ) -> CodegenResult<VCode<inst::Inst>> {
        let emit_info = EmitInfo::new(self.flags.clone(), self.isa_flags.clone(), self.mode);
        let sigs = SigSet::new::<abi::Arm32MachineDeps>(func, &self.flags)?;
        let abi = abi::Arm32Callee::new(func, self, &self.isa_flags, &sigs)?;
        compile::compile::<Arm32Backend>(
            func,
            domtree,
            loop_analysis,
            regalloc_ctx,
            self,
            abi,
            emit_info,
            sigs,
            ctrl_plane,
        )
    }
}

impl TargetIsa for Arm32Backend {
    fn compile_function(
        &self,
        func: &Function,
        domtree: &DominatorTree,
        loop_analysis: &LoopAnalysis,
        regalloc_ctx: &mut regalloc2::Ctx,
        want_disasm: bool,
        ctrl_plane: &mut ControlPlane,
    ) -> CodegenResult<CompiledCodeStencil> {
        let expanded;
        let (new_domtree, mut new_loop_analysis);
        let (func, domtree, loop_analysis) = match expand::run(func) {
            Some(new) => {
                expanded = new;
                let cfg = ControlFlowGraph::with_function(&expanded);
                new_domtree = DominatorTree::with_function(&expanded, &cfg);
                new_loop_analysis = LoopAnalysis::new();
                new_loop_analysis.compute(&expanded, &cfg, &new_domtree);
                (&expanded, &new_domtree, &new_loop_analysis)
            }
            None => (func, domtree, loop_analysis),
        };
        // This doesn't change the control flow, so `domtree` and `loop_analysis` remain valid.
        let without_floats;
        let func = if self.isa_flags.soft_float() {
            let call_conv = CallConv::triple_default(&self.triple);
            without_floats = soft_float::run(func, &self.flags, call_conv)?;
            &without_floats
        } else {
            func
        };
        let vcode = self.compile_vcode(func, domtree, loop_analysis, regalloc_ctx, ctrl_plane)?;

        let want_disasm = want_disasm || log::log_enabled!(log::Level::Debug);
        let emit_result = vcode.emit(&regalloc_ctx.output, want_disasm, &self.flags, ctrl_plane)?;
        let value_labels_ranges = emit_result.value_labels_ranges;
        let mut buffer = emit_result.buffer;
        if self.isa_flags.thumb_mode() {
            // `nop.w`. See `Inst::gen_nop_units`.
            buffer.nop_units = vec![vec![0xaf, 0xf3, 0x00, 0x80]];
        }

        if let Some(disasm) = emit_result.disasm.as_ref() {
            log::debug!("disassembly:\n{disasm}");
        }

        Ok(CompiledCodeStencil(CompiledCode {
            buffer,
            constants: emit_result.constants,
            vcode: emit_result.disasm,
            value_labels_ranges,
            bb_starts: emit_result.bb_offsets,
            bb_edges: emit_result.bb_edges,
        }))
    }

    fn name(&self) -> &'static str {
        "arm32"
    }

    fn dynamic_vector_bytes(&self, _dynamic_ty: ir::Type) -> u32 {
        0
    }

    fn triple(&self) -> &Triple {
        &self.triple
    }

    fn flags(&self) -> &shared_settings::Flags {
        &self.flags
    }

    fn isa_flags(&self) -> Vec<shared_settings::Value> {
        self.isa_flags.iter().collect()
    }

    fn isa_flags_hash_key(&self) -> IsaFlagsHashKey<'_> {
        IsaFlagsHashKey(self.isa_flags.hash_key())
    }

    #[cfg(feature = "unwind")]
    fn emit_unwind_info(
        &self,
        result: &crate::machinst::CompiledCode,
        kind: crate::isa::unwind::UnwindInfoKind,
    ) -> CodegenResult<Option<crate::isa::unwind::UnwindInfo>> {
        use crate::isa::unwind::{UnwindInfo, UnwindInfoKind, arm_ehabi};
        Ok(match kind {
            UnwindInfoKind::ArmEhabi => {
                let fp = inst::regs::fp_enc(self.isa_flags.thumb_mode());
                Some(UnwindInfo::ArmEhabi(
                    arm_ehabi::create_unwind_info_from_insts(&result.buffer.unwind_info, fp),
                ))
            }
            UnwindInfoKind::SystemV => {
                let mapper = inst::unwind::systemv::RegisterMapper {
                    thumb: self.isa_flags.thumb_mode(),
                };
                Some(UnwindInfo::SystemV(
                    crate::isa::unwind::systemv::create_unwind_info_from_insts(
                        &result.buffer.unwind_info,
                        result.buffer.data().len(),
                        &mapper,
                    )?,
                ))
            }
            _ => None,
        })
    }

    #[cfg(feature = "unwind")]
    fn create_systemv_cie(&self) -> Option<gimli::write::CommonInformationEntry> {
        Some(inst::unwind::systemv::create_cie())
    }

    #[cfg(feature = "unwind")]
    fn map_regalloc_reg_to_dwarf(
        &self,
        reg: crate::machinst::Reg,
    ) -> Result<u16, crate::isa::unwind::systemv::RegisterMappingError> {
        inst::unwind::systemv::map_reg(reg).map(|reg| reg.0)
    }

    fn text_section_builder(&self, num_funcs: usize) -> Box<dyn TextSectionBuilder> {
        Box::new(MachTextSectionBuilder::<inst::Inst>::new(num_funcs))
    }

    fn function_alignment(&self) -> FunctionAlignment {
        inst::Inst::function_alignment()
    }

    fn function_addresses_have_thumb_bit(&self) -> bool {
        self.mode == asm::Mode::T32
    }

    fn page_size_align_log2(&self) -> u8 {
        debug_assert_eq!(1 << 12, 0x1000);
        12
    }

    #[cfg(feature = "disas")]
    fn to_capstone(&self) -> Result<capstone::Capstone, capstone::Error> {
        use capstone::prelude::*;
        let mode = match self.mode {
            asm::Mode::A32 => arch::arm::ArchMode::Arm,
            _ => arch::arm::ArchMode::Thumb,
        };
        let mut cs = Capstone::new().arm().mode(mode).build()?;
        cs.set_skipdata(true)?;
        Ok(cs)
    }

    fn pretty_print_reg(&self, reg: Reg, _size: u8) -> String {
        inst::reg_name(reg)
    }

    fn has_native_fma(&self) -> bool {
        false
    }

    fn has_native_f64(&self) -> bool {
        // The library calls for `soft_float` include those for `f64`.
        self.isa_flags.has_fp64() || self.isa_flags.soft_float()
    }

    fn has_round(&self) -> bool {
        false
    }

    fn supports_vector_load_store(&self, ty: Type) -> bool {
        // Loads and stores work on all cores, but frontends take them as a sign
        // that the arithmetic does too.
        let has_simd = self.has_neon() || (self.has_dsp && !self.isa_flags.soft_float());
        has_simd && ty.is_vector() && ty.bits() <= 128
    }

    fn has_blendv_lowering(&self, _: Type) -> bool {
        false
    }

    fn has_x86_pshufb_lowering(&self) -> bool {
        false
    }

    fn has_x86_pmulhrsw_lowering(&self) -> bool {
        false
    }

    fn has_x86_pmaddubsw_lowering(&self) -> bool {
        false
    }

    fn default_argument_extension(&self) -> ir::ArgumentExtension {
        ir::ArgumentExtension::None
    }
}

impl fmt::Display for Arm32Backend {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("MachBackend")
            .field("name", &self.name())
            .field("triple", &self.triple())
            .field("flags", &format!("{}", self.flags()))
            .finish()
    }
}

/// Create a new `isa::Builder`.
pub fn isa_builder(triple: Triple) -> IsaBuilder {
    match triple.architecture {
        Architecture::Arm(..) => {}
        _ => unreachable!(),
    }
    IsaBuilder {
        triple,
        setup: arm32_settings::builder(),
        constructor: isa_constructor,
    }
}

fn isa_constructor(
    triple: Triple,
    shared_flags: Flags,
    builder: &shared_settings::Builder,
) -> CodegenResult<OwnedTargetIsa> {
    // Thumb triples imply `thumb_mode`, which the ABI code relies on.
    let mut builder = builder.clone();
    if matches!(triple.architecture, Architecture::Arm(arm) if arm.is_thumb()) {
        builder.enable("thumb_mode").unwrap();
    }
    let isa_flags = arm32_settings::Flags::new(&shared_flags, &builder);
    let backend = Arm32Backend::new_with_flags(triple, shared_flags, isa_flags);
    Ok(backend.wrapped())
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::cursor::{Cursor, FuncCursor};
    use crate::ir::types::{I8X16, I32};
    use crate::ir::{AbiParam, ArgumentPurpose, InstBuilder, Signature, UserFuncName};
    use alloc::string::ToString;
    use core::str::FromStr;

    /// With debug info, `vmctx` is kept alive until the function returns.
    #[test]
    fn vmctx_dummy_use() {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params
            .push(AbiParam::special(I32, ArgumentPurpose::VMContext));
        sig.returns.push(AbiParam::new(I32));
        let mut func = Function::with_name_signature(UserFuncName::testcase("f"), sig);
        func.dfg.collect_debug_info();
        let block = func.dfg.make_block();
        let vmctx = func.dfg.append_block_param(block, I32);
        let mut pos = FuncCursor::new(&mut func);
        pos.insert_block(block);
        let result = pos.ins().iadd_imm_s(vmctx, 1);
        pos.ins().return_(&[result]);

        let isa = isa_builder(Triple::from_str("armv7").unwrap())
            .finish(Flags::new(shared_settings::builder()))
            .unwrap();
        let mut ctx = crate::Context::for_function(func);
        ctx.set_disasm(true);
        let code = ctx.compile(&*isa, &mut Default::default()).unwrap();
        let vcode = code.vcode.as_ref().unwrap().to_string();
        assert!(vcode.contains("dummy_use"), "{vcode}");
    }

    /// Vectors need the DSP instructions, which the Cortex-M3 lacks.
    #[test]
    fn vector_support() {
        for (triple, expected) in [
            ("armv7", true),
            ("thumbv7em", true),
            ("thumbv7m", false),
            ("thumbv8m.base", false),
        ] {
            let isa = isa_builder(Triple::from_str(triple).unwrap())
                .finish(Flags::new(shared_settings::builder()))
                .unwrap();
            assert_eq!(isa.supports_vector_load_store(I8X16), expected, "{triple}");
        }
    }
}
