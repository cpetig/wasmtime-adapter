//! This module defines arm32 (AArch32 / A32) machine instruction types.

use crate::binemit::{Addend, CodeOffset, Reloc};
use crate::ir::types::{F16, F32, F64, F128, I8, I16, I32, I64, I128};
use crate::ir::{Type, types};
use crate::isa::arm32::abi::Arm32MachineDeps;
use crate::isa::{self, FunctionAlignment};
use crate::machinst::*;
use crate::{CodegenError, CodegenResult};

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;
use cranelift_assembler_arm32 as asm;
use regalloc2::RegClass;
use smallvec::{SmallVec, smallvec};

pub mod args;
pub use self::args::*;
pub mod regs;
pub use self::regs::*;
pub mod emit;
pub mod neon;
pub mod unwind;
pub use self::emit::*;

#[cfg(test)]
mod emit_tests;

// The `Inst` type itself is generated from `inst.isle` and re-exported here so
// that the rest of the backend can refer to `Inst` variants directly.
pub use crate::isa::arm32::lower::isle::generated_code::MInst as Inst;

/// Additional information for `return_call[_ind]` instructions, left out of
/// line to lower the size of the `Inst` enum.
#[derive(Clone, Debug)]
pub struct ReturnCallInfo<T> {
    /// Where this call is going to.
    pub dest: T,
    /// Arguments to the call instruction.
    pub uses: CallArgList,
    /// The size of the new stack frame's stack arguments. It must already be
    /// allocated on the stack.
    pub new_stack_arg_size: u32,
    /// The calling convention of both the caller and the callee.
    pub call_conv: isa::CallConv,
}

//=============================================================================
// Operand collection.

fn arm32_get_operands(inst: &mut Inst, collector: &mut impl OperandVisitor) {
    // Only collect virtual (allocatable) registers as operands. Physical
    // registers such as sp/fp/lr are fixed in the encoding and are not tracked
    // by the register allocator.
    fn use_if_virtual(collector: &mut impl OperandVisitor, reg: &mut Reg) {
        if reg.to_real_reg().is_none() {
            collector.reg_use(reg);
        }
    }
    fn def_if_virtual(collector: &mut impl OperandVisitor, reg: &mut Writable<Reg>) {
        if reg.to_reg().to_real_reg().is_none() {
            collector.reg_def(reg);
        }
    }

    match inst {
        Inst::Nop0
        | Inst::Nop4
        | Inst::Ret
        | Inst::AdjustSp { .. }
        | Inst::Jump { .. }
        | Inst::CondBr { .. }
        | Inst::Push { .. }
        | Inst::Pop { .. }
        | Inst::FpuPush { .. }
        | Inst::FpuPop { .. }
        | Inst::Unwind { .. } => {}
        Inst::DummyUse { reg } => collector.reg_use(reg),
        Inst::Neon { inst } => inst.get_operands(collector),

        Inst::BrTable { index, tmp, .. } => {
            use_if_virtual(collector, index);
            if tmp.to_reg().to_real_reg().is_none() {
                collector.reg_early_def(tmp);
            }
        }

        Inst::MovImm { rd, .. }
        | Inst::MovRotImm { rd, .. }
        | Inst::MvnRotImm { rd, .. }
        | Inst::Movw { rd, .. }
        | Inst::Movt { rd, .. } => def_if_virtual(collector, rd),

        Inst::MovReg { rd, rm } | Inst::MvnReg { rd, rm } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::AluRRR { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::AluRRImm { rd, rn, .. } => {
            use_if_virtual(collector, rn);
            def_if_virtual(collector, rd);
        }
        Inst::AluRRRFlags { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::ShiftImm { rd, rm, .. } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::ShiftReg { rd, rm, rs, .. } => {
            use_if_virtual(collector, rm);
            use_if_virtual(collector, rs);
            def_if_virtual(collector, rd);
        }
        Inst::Mul { rd, rn, rm } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::DspMul3 { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::Mla { rd, rn, rm, ra } | Inst::Mls { rd, rn, rm, ra } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            use_if_virtual(collector, ra);
            def_if_virtual(collector, rd);
        }
        Inst::SDiv { rd, rn, rm } | Inst::UDiv { rd, rn, rm } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::UDivRem32 {
            q,
            r,
            n,
            d,
            cnt,
            tmp,
        } => {
            // The quotient is computed in place in the dividend's register
            // (operand 0); the divisor must stay live (and distinct from the
            // quotient) throughout, hence a late use. The scratch registers
            // are written before the last read of an input.
            collector.reg_use(n);
            collector.reg_late_use(d);
            collector.reg_reuse_def(q, 0);
            collector.reg_early_def(r);
            collector.reg_early_def(cnt);
            collector.reg_early_def(tmp);
        }
        Inst::BitRR { rd, rm, .. } | Inst::ExtRR { rd, rm, .. } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::CSet { rd, .. } => def_if_virtual(collector, rd),
        Inst::CSel { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            // `rd` is written before the inputs are all consumed (the default
            // move), so keep it distinct from the operands.
            if rd.to_reg().to_real_reg().is_none() {
                collector.reg_early_def(rd);
            }
        }
        Inst::Sat { rd, rm, .. } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::Bfi { rd, ri, rn, .. } => {
            // `bfi` keeps the bits of `rd` outside the field, so `rd` is
            // tied to the input `ri`.
            collector.reg_use(ri);
            collector.reg_use(rn);
            collector.reg_reuse_def(rd, 0);
        }
        Inst::QAlu { rd, rm, rn, .. } => {
            use_if_virtual(collector, rm);
            use_if_virtual(collector, rn);
            def_if_virtual(collector, rd);
        }
        Inst::Sel { rd, rn, rm }
        | Inst::Pkh { rd, rn, rm, .. }
        | Inst::ParAlu { rd, rn, rm, .. }
        | Inst::ExtAdd { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::Udf { .. }
        | Inst::Bkpt
        | Inst::SequencePoint
        | Inst::TrapIf { .. }
        | Inst::Barrier { .. } => {}

        Inst::UDivRem64 {
            q_lo,
            q_hi,
            r_lo,
            r_hi,
            n_lo,
            n_hi,
            d_lo,
            d_hi,
            cnt,
            tmp,
            ..
        } => {
            // The quotient is computed in place in the dividend's registers
            // (operands 0 and 1); the divisor must stay live (and distinct
            // from the quotient) throughout, hence late uses. Everything else
            // is written before the last read of an input.
            collector.reg_use(n_lo);
            collector.reg_use(n_hi);
            collector.reg_late_use(d_lo);
            collector.reg_late_use(d_hi);
            collector.reg_reuse_def(q_lo, 0);
            collector.reg_reuse_def(q_hi, 1);
            collector.reg_early_def(r_lo);
            collector.reg_early_def(r_hi);
            collector.reg_early_def(cnt);
            collector.reg_early_def(tmp);
        }
        Inst::AtomicRmw {
            rd,
            addr,
            operand,
            tmp1,
            tmp2,
            ..
        } => {
            use_if_virtual(collector, addr);
            use_if_virtual(collector, operand);
            for d in [rd, tmp1, tmp2] {
                if d.to_reg().to_real_reg().is_none() {
                    collector.reg_early_def(d);
                }
            }
        }
        Inst::AtomicCas {
            rd,
            addr,
            expected,
            new,
            tmp,
            ..
        } => {
            use_if_virtual(collector, addr);
            use_if_virtual(collector, expected);
            use_if_virtual(collector, new);
            for d in [rd, tmp] {
                if d.to_reg().to_real_reg().is_none() {
                    collector.reg_early_def(d);
                }
            }
        }

        // The 64-bit atomics pin every operand to a fixed even/odd register
        // layout: r0/r1 (old value), r2/r3 (new/store value), r4 (addr),
        // r5/r6 (operand/expected), r7 (store-exclusive result). A32's paired
        // exclusive instructions require consecutive even/odd pairs, which
        // regalloc2 cannot express, so the pairs must be fixed physical
        // registers.
        Inst::AtomicRmw64 {
            rd_lo,
            rd_hi,
            addr,
            operand_lo,
            operand_hi,
            tmp_new_lo,
            tmp_new_hi,
            tmp_res,
            ..
        } => {
            collector.reg_fixed_use(addr, xreg(4));
            collector.reg_fixed_use(operand_lo, xreg(5));
            collector.reg_fixed_use(operand_hi, xreg(6));
            collector.reg_fixed_def(rd_lo, xreg(0));
            collector.reg_fixed_def(rd_hi, xreg(1));
            collector.reg_fixed_def(tmp_new_lo, xreg(2));
            collector.reg_fixed_def(tmp_new_hi, xreg(3));
            collector.reg_fixed_def(tmp_res, xreg(8));
        }
        Inst::AtomicCas64 {
            rd_lo,
            rd_hi,
            addr,
            expected_lo,
            expected_hi,
            new_lo,
            new_hi,
            tmp_res,
        } => {
            collector.reg_fixed_use(addr, xreg(4));
            collector.reg_fixed_use(expected_lo, xreg(5));
            collector.reg_fixed_use(expected_hi, xreg(6));
            collector.reg_fixed_use(new_lo, xreg(2));
            collector.reg_fixed_use(new_hi, xreg(3));
            collector.reg_fixed_def(rd_lo, xreg(0));
            collector.reg_fixed_def(rd_hi, xreg(1));
            collector.reg_fixed_def(tmp_res, xreg(8));
        }
        Inst::AtomicLoad64 { rd_lo, rd_hi, addr } => {
            collector.reg_fixed_use(addr, xreg(4));
            collector.reg_fixed_def(rd_lo, xreg(0));
            collector.reg_fixed_def(rd_hi, xreg(1));
        }
        Inst::AtomicStore64 {
            addr,
            src_lo,
            src_hi,
            scratch_lo,
            scratch_hi,
            tmp_res,
        } => {
            collector.reg_fixed_use(addr, xreg(4));
            collector.reg_fixed_use(src_lo, xreg(2));
            collector.reg_fixed_use(src_hi, xreg(3));
            collector.reg_fixed_def(scratch_lo, xreg(0));
            collector.reg_fixed_def(scratch_hi, xreg(1));
            collector.reg_fixed_def(tmp_res, xreg(8));
        }

        Inst::FpuRRR { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::FpuRR { rd, rm, .. }
        | Inst::FpuRRPair { rd, rm, .. }
        | Inst::VcvtPair { rd, rm, .. }
        | Inst::FpuMovHiLo { rd, rm } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::FpuRRRPair { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::FpuInsHi { rd, ri, rn } => {
            // Only the high half of `rd` is written, so `rd` is tied to the
            // input `ri`.
            collector.reg_use(ri);
            collector.reg_use(rn);
            collector.reg_reuse_def(rd, 0);
        }
        Inst::FpuLoad { rd, mem, .. } => {
            mem.get_operands(collector);
            def_if_virtual(collector, rd);
        }
        Inst::FpuStore { rt, mem, .. } => {
            use_if_virtual(collector, rt);
            mem.get_operands(collector);
        }
        Inst::MovToFpu32 { rd, rt } => {
            use_if_virtual(collector, rt);
            def_if_virtual(collector, rd);
        }
        Inst::MovToFpu64 { rd, rt_lo, rt_hi } => {
            use_if_virtual(collector, rt_lo);
            use_if_virtual(collector, rt_hi);
            def_if_virtual(collector, rd);
        }
        Inst::MovFromFpu32 { rt, rm } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rt);
        }
        Inst::MovFromFpu64 { rt_lo, rt_hi, rm } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rt_lo);
            def_if_virtual(collector, rt_hi);
        }
        Inst::VcmpMrs { rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
        }
        Inst::VcvtFF { rd, rm, .. }
        | Inst::VcvtToInt { rd, rm, .. }
        | Inst::VcvtFromInt { rd, rm, .. } => {
            use_if_virtual(collector, rm);
            def_if_virtual(collector, rd);
        }
        Inst::FpuCSel { rd, rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            if rd.to_reg().to_real_reg().is_none() {
                collector.reg_early_def(rd);
            }
        }
        Inst::LoadEx { rt, rn, .. } => {
            use_if_virtual(collector, rn);
            def_if_virtual(collector, rt);
        }
        Inst::StoreEx { rd, rt, rn, .. } => {
            use_if_virtual(collector, rt);
            use_if_virtual(collector, rn);
            def_if_virtual(collector, rd);
        }
        Inst::Bfx { rd, rn, .. } => {
            use_if_virtual(collector, rn);
            def_if_virtual(collector, rd);
        }
        Inst::Umull {
            rd_lo,
            rd_hi,
            rn,
            rm,
        }
        | Inst::Smull {
            rd_lo,
            rd_hi,
            rn,
            rm,
        } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
            // From ARMv6 on, the destinations may overlap the inputs; they
            // only have to differ from each other, which two defs guarantee.
            def_if_virtual(collector, rd_lo);
            def_if_virtual(collector, rd_hi);
        }
        Inst::CmpRR { rn, rm, .. } => {
            use_if_virtual(collector, rn);
            use_if_virtual(collector, rm);
        }
        Inst::CmpRImm { rn, .. } => use_if_virtual(collector, rn),

        Inst::Store { rt, mem, .. } => {
            use_if_virtual(collector, rt);
            mem.get_operands(collector);
        }
        Inst::Load { rt, mem, .. } => {
            mem.get_operands(collector);
            def_if_virtual(collector, rt);
        }
        Inst::LoadAddr { rd, mem } => {
            mem.get_operands(collector);
            def_if_virtual(collector, rd);
        }

        Inst::Call { info, .. } => {
            let CallInfo { uses, defs, .. } = &mut **info;
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }
        Inst::ReturnCall { info, .. } => {
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        Inst::ReturnCallInd { info, .. } => {
            // The target is moved out of the way before the frame is restored.
            collector.reg_use(&mut info.dest);
            for CallArgPair { vreg, preg } in &mut info.uses {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
        // These are only used in prologues, after register allocation.
        Inst::StackLimitJump { .. } | Inst::StackProbeLoop { .. } => {}
        Inst::LabelAddress { dst, .. } => collector.reg_def(dst),
        Inst::LoadExtName { rd, .. }
        | Inst::LoadExtNameNear { rd, .. }
        | Inst::LoadExtNameGot { rd, .. } => {
            collector.reg_def(rd);
        }
        Inst::ElfTlsGetAddr { rd, .. } => {
            // r0 is both the argument and the result of `__tls_get_addr`.
            collector.reg_fixed_def(rd, xreg(0));
            let mut clobbers =
                Arm32MachineDeps::get_regs_clobbered_by_call(isa::CallConv::SystemV, false);
            clobbers.remove(preg(0));
            collector.reg_clobbers(clobbers);
        }
        Inst::CallInd { info, .. } => {
            let CallInfo {
                dest, uses, defs, ..
            } = &mut **info;
            collector.reg_use(dest);
            for CallArgPair { vreg, preg } in uses {
                collector.reg_fixed_use(vreg, *preg);
            }
            for CallRetPair { vreg, location } in defs {
                match location {
                    RetLocation::Reg(preg, ..) => collector.reg_fixed_def(vreg, *preg),
                    RetLocation::Stack(..) => collector.any_def(vreg),
                }
            }
            collector.reg_clobbers(info.clobbers);
            if let Some(try_call_info) = &mut info.try_call_info {
                try_call_info.collect_operands(collector);
            }
        }

        Inst::Args { args } => {
            for ArgPair { vreg, preg } in args {
                collector.reg_fixed_def(vreg, *preg);
            }
        }
        Inst::Rets { rets } => {
            for RetPair { vreg, preg } in rets {
                collector.reg_fixed_use(vreg, *preg);
            }
        }
    }
}

/// The `, ror #n` suffix of an extend's operand (empty for no rotation).
fn ror_suffix(rotation: u8) -> String {
    match rotation {
        0 => String::new(),
        n => alloc::format!(", ror #{n}"),
    }
}

impl Inst {
    /// Whether this instruction is emitted as exactly one instruction that
    /// neither reads nor needs to preserve the condition flags, and that the
    /// Thumb encoder may therefore encode with a flag-clobbering 16-bit
    /// instruction (`movs`, `adds`, `muls`, ...) when the flags are dead
    /// (see `EmitState::flags_live`).
    ///
    /// `adc`/`sbc` read the carry flag and are excluded.
    pub(crate) fn may_clobber_flags(&self) -> bool {
        match self {
            Inst::MovRotImm { .. }
            | Inst::MvnReg { .. }
            | Inst::ShiftImm { .. }
            | Inst::ShiftReg { .. }
            | Inst::Mul { .. } => true,
            Inst::AluRRR { op, .. } | Inst::AluRRImm { op, .. } => {
                !matches!(op, ALUOp::Adc | ALUOp::Sbc)
            }
            _ => false,
        }
    }

    /// Whether this instruction leaves flags that a later instruction of the
    /// same block may read (the producers: compares, flag-setting ALU
    /// operations and `vcmp`+`vmrs`).
    pub(crate) fn sets_live_flags(&self) -> bool {
        matches!(
            self,
            Inst::CmpRR { .. }
                | Inst::CmpRImm { .. }
                | Inst::AluRRRFlags { .. }
                | Inst::VcmpMrs { .. }
        )
    }
}

impl MachInst for Inst {
    type LabelUse = LabelUse;
    type ABIMachineSpec = Arm32MachineDeps;

    // The undefined instruction `udf`. Used to fill trap-reachable padding.
    const TRAP_OPCODE: &'static [u8] = &0xe7f000f0u32.to_le_bytes();

    fn gen_dummy_use(reg: Reg) -> Self {
        Inst::DummyUse { reg }
    }

    fn canonical_type_for_rc(rc: RegClass) -> Type {
        match rc {
            RegClass::Int => I32,
            RegClass::Float => F64,
            RegClass::Vector => types::I8X16,
        }
    }

    fn is_safepoint(&self) -> bool {
        matches!(self, Inst::Call { .. } | Inst::CallInd { .. })
    }

    fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        arm32_get_operands(self, collector);
    }

    fn is_move(&self) -> Option<(Writable<Reg>, Reg)> {
        match self {
            Inst::MovReg { rd, rm } => Some((*rd, *rm)),
            _ => None,
        }
    }

    fn is_included_in_clobbers(&self) -> bool {
        !matches!(self, Inst::Args { .. })
    }

    fn is_trap(&self) -> bool {
        matches!(self, Inst::Udf { .. })
    }

    fn is_args(&self) -> bool {
        matches!(self, Inst::Args { .. })
    }

    fn call_type(&self) -> CallType {
        match self {
            Inst::Call { .. } | Inst::CallInd { .. } | Inst::ElfTlsGetAddr { .. } => {
                CallType::Regular
            }
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => CallType::TailCall,
            _ => CallType::None,
        }
    }

    fn is_term(&self) -> MachTerminator {
        match self {
            Inst::Rets { .. } => MachTerminator::Ret,
            Inst::ReturnCall { .. } | Inst::ReturnCallInd { .. } => MachTerminator::RetCall,
            Inst::Call { info, .. } if info.try_call_info.is_some() => MachTerminator::Branch,
            Inst::CallInd { info, .. } if info.try_call_info.is_some() => MachTerminator::Branch,
            Inst::Jump { .. } | Inst::CondBr { .. } | Inst::BrTable { .. } => {
                MachTerminator::Branch
            }
            _ => MachTerminator::None,
        }
    }

    fn is_mem_access(&self) -> bool {
        matches!(self, Inst::Load { .. } | Inst::Store { .. })
    }

    fn gen_move(to_reg: Writable<Reg>, from_reg: Reg, _ty: Type) -> Inst {
        if to_reg.to_reg().class() == RegClass::Float {
            // A `vmov.f64` copies the whole D register, which is correct for an
            // f32 held in the low half too.
            Inst::FpuRR {
                op: FpuOp2::Vmov,
                size: FpuSize::F64,
                rd: to_reg,
                rm: from_reg,
            }
        } else {
            Inst::MovReg {
                rd: to_reg,
                rm: from_reg,
            }
        }
    }

    fn gen_nop(preferred_size: usize) -> Inst {
        if preferred_size == 0 {
            return Inst::Nop0;
        }
        assert!(preferred_size >= 4);
        Inst::Nop4
    }

    // The mode is not known here, so this is the A32 instruction:
    // `compile_function` replaces it in the finished buffer of Thumb code. It is
    // also used to separate stack maps at the same offset, but they are only
    // recorded after a call here.
    fn gen_nop_units() -> Vec<Vec<u8>> {
        vec![0xe320f000u32.to_le_bytes().to_vec()]
    }

    fn rc_for_type(ty: &Type) -> CodegenResult<(&[RegClass], &[Type])> {
        match *ty {
            I8 => Ok((&[RegClass::Int], &[I8])),
            I16 => Ok((&[RegClass::Int], &[I16])),
            I32 => Ok((&[RegClass::Int], &[I32])),
            // 64-bit values are held in a pair of 32-bit integer registers.
            I64 => Ok((&[RegClass::Int, RegClass::Int], &[I32, I32])),
            // 128-bit integers are held in four of them, and so is an `f128`, for
            // which there are no instructions.
            I128 | F128 => Ok((&[RegClass::Int; 4], &[I32; 4])),
            // Floats live in VFP registers (an f32 in the low half of a D reg).
            // An f16 is in the low half of an f32, with undefined upper bits.
            F16 => Ok((&[RegClass::Float], &[F32])),
            F32 => Ok((&[RegClass::Float], &[F32])),
            F64 => Ok((&[RegClass::Float], &[F64])),
            // 128-bit vectors are held in two D registers (low and high 64
            // bits), each an independent register like the halves of an
            // `i64`, so no aligned Q-register pair is needed. Operations on
            // them move each half to a pair of integer registers.
            ty if ty.is_vector() && ty.bits() == 128 => {
                Ok((&[RegClass::Float, RegClass::Float], &[F64, F64]))
            }
            _ => Err(CodegenError::Unsupported(alloc::format!(
                "Unsupported type on arm32 (only integers, floats and 128-bit vectors are implemented so far): {ty}"
            ))),
        }
    }

    fn gen_jump(target: MachLabel) -> Inst {
        Inst::Jump { dest: target }
    }

    fn worst_case_size() -> CodeOffset {
        // Must be an upper bound on the number of bytes any single (non
        // jump-table) instruction emits, since the buffer uses it as the
        // per-instruction island lookahead. The largest such sequence is the
        // 64-bit atomic min/max RMW loop, which expands to 10 words (40 bytes).
        // Inline jump tables manage their own islands and are exempt.
        44
    }

    fn worst_case_island_growth() -> CodeOffset {
        8
    }

    fn function_alignment() -> FunctionAlignment {
        FunctionAlignment {
            minimum: 4,
            preferred: 4,
        }
    }
}

//=============================================================================
// Pretty-printing.

impl Inst {
    pub(crate) fn print_with_state(&self, _state: &mut EmitState) -> String {
        let r = |reg: Reg| reg_name(reg);
        let reglist = |mask: u32| -> String {
            let names: Vec<String> = (0..16)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| reg_name(xreg(i)))
                .collect();
            alloc::format!("{{{}}}", names.join(", "))
        };
        match self {
            Inst::Nop0 => "nop-zero-len".to_string(),
            Inst::Nop4 => "nop".to_string(),
            Inst::Neon { inst } => inst.print(),
            Inst::DummyUse { reg } => alloc::format!("dummy_use {}", r(*reg)),
            Inst::Unwind { inst } => alloc::format!("unwind {inst:?}"),
            Inst::Ret => "bx lr".to_string(),
            Inst::MovImm { rd, imm } => {
                let rd = r(rd.to_reg());
                if *imm >> 16 == 0 {
                    alloc::format!("movw {rd}, #{imm}")
                } else {
                    alloc::format!("movw {rd}, #{}; movt {rd}, #{}", imm & 0xffff, imm >> 16)
                }
            }
            Inst::MovRotImm { rd, imm } => {
                alloc::format!("mov {}, #{}", r(rd.to_reg()), *imm)
            }
            Inst::MvnRotImm { rd, imm } => {
                alloc::format!("mvn {}, #{}", r(rd.to_reg()), *imm)
            }
            Inst::Movw { rd, imm16 } => alloc::format!("movw {}, #{}", r(rd.to_reg()), imm16),
            Inst::Movt { rd, imm16 } => alloc::format!("movt {}, #{}", r(rd.to_reg()), imm16),
            Inst::MovReg { rd, rm } => {
                alloc::format!("mov {}, {}", r(rd.to_reg()), r(*rm))
            }
            Inst::MvnReg { rd, rm } => {
                alloc::format!("mvn {}, {}", r(rd.to_reg()), r(*rm))
            }
            Inst::AluRRR { op, rd, rn, rm } => {
                alloc::format!("{} {}, {}, {}", op.name(), r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::AluRRImm { op, rd, rn, imm } => {
                alloc::format!("{} {}, {}, #{}", op.name(), r(rd.to_reg()), r(*rn), *imm)
            }
            Inst::AluRRRFlags { op, rd, rn, rm } => {
                alloc::format!("{}s {}, {}, {}", op.name(), r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::ShiftImm { op, rd, rm, amount } => {
                alloc::format!("{} {}, {}, #{}", op.name(), r(rd.to_reg()), r(*rm), amount)
            }
            Inst::ShiftReg { op, rd, rm, rs } => {
                alloc::format!("{} {}, {}, {}", op.name(), r(rd.to_reg()), r(*rm), r(*rs))
            }
            Inst::Mul { rd, rn, rm } => {
                alloc::format!("mul {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::Mla { rd, rn, rm, ra } => {
                alloc::format!("mla {}, {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm), r(*ra))
            }
            Inst::Mls { rd, rn, rm, ra } => {
                alloc::format!("mls {}, {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm), r(*ra))
            }
            Inst::Bfx {
                op,
                rd,
                rn,
                lsb,
                width,
            } => alloc::format!(
                "{} {}, {}, #{}, #{}",
                op.name(),
                r(rd.to_reg()),
                r(*rn),
                lsb,
                width
            ),
            Inst::Umull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            }
            | Inst::Smull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let mnem = match self {
                    Inst::Umull { .. } => "umull",
                    _ => "smull",
                };
                alloc::format!(
                    "{mnem} {}, {}, {}, {}",
                    r(rd_lo.to_reg()),
                    r(rd_hi.to_reg()),
                    r(*rn),
                    r(*rm)
                )
            }
            Inst::SDiv { rd, rn, rm } => {
                alloc::format!("sdiv {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::UDiv { rd, rn, rm } => {
                alloc::format!("udiv {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::UDivRem32 {
                q,
                r: rem,
                d,
                cnt,
                tmp,
                ..
            } => alloc::format!(
                "udivrem32 {}, {}, {}, {}, {}",
                r(q.to_reg()),
                r(rem.to_reg()),
                r(*d),
                r(cnt.to_reg()),
                r(tmp.to_reg())
            ),
            Inst::BitRR { op, rd, rm } => {
                alloc::format!("{} {}, {}", op.name(), r(rd.to_reg()), r(*rm))
            }
            Inst::ExtRR {
                op,
                rd,
                rm,
                rotation,
            } => {
                let ror = ror_suffix(*rotation);
                alloc::format!("{} {}, {}{ror}", op.name(), r(rd.to_reg()), r(*rm))
            }
            Inst::CSet { cond, rd } => {
                let rd = r(rd.to_reg());
                alloc::format!("mov {rd}, #0; mov{} {rd}, #1", cond.name())
            }
            Inst::CSel { cond, rd, rn, rm } => {
                let rd = r(rd.to_reg());
                alloc::format!("mov {rd}, {}; mov{} {rd}, {}", r(*rm), cond.name(), r(*rn))
            }
            Inst::Bfi {
                rd,
                ri: _,
                rn,
                lsb,
                width,
            } => {
                alloc::format!("bfi {}, {}, #{}, #{}", r(rd.to_reg()), r(*rn), lsb, width)
            }
            Inst::QAlu { op, rd, rm, rn } => {
                alloc::format!("{} {}, {}, {}", op.name(), r(rd.to_reg()), r(*rm), r(*rn))
            }
            Inst::Sat {
                op,
                rd,
                sat_bits,
                rm,
            } => alloc::format!(
                "{} {}, #{}, {}",
                op.name(),
                r(rd.to_reg()),
                sat_bits,
                r(*rm)
            ),
            Inst::ParAlu { op, rd, rn, rm } => {
                alloc::format!("{} {}, {}, {}", op.name(), r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::ExtAdd {
                op,
                rd,
                rn,
                rm,
                rotation,
            } => {
                let ror = ror_suffix(*rotation);
                alloc::format!(
                    "{} {}, {}, {}{ror}",
                    op.name(),
                    r(rd.to_reg()),
                    r(*rn),
                    r(*rm)
                )
            }
            Inst::DspMul3 { op, rd, rn, rm } => {
                alloc::format!("{} {}, {}, {}", op.name(), r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::Sel { rd, rn, rm } => {
                alloc::format!("sel {}, {}, {}", r(rd.to_reg()), r(*rn), r(*rm))
            }
            Inst::Pkh {
                op,
                rd,
                rn,
                rm,
                shift,
            } => {
                // `pkhtb` without a shift is `asr #32`.
                let sh = match (op, shift) {
                    (PkhOp::Pkhbt, 0) => String::new(),
                    (PkhOp::Pkhbt, n) => alloc::format!(", lsl #{n}"),
                    (PkhOp::Pkhtb, 0) => String::from(", asr #32"),
                    (PkhOp::Pkhtb, n) => alloc::format!(", asr #{n}"),
                };
                alloc::format!(
                    "{} {}, {}, {}{sh}",
                    op.name(),
                    r(rd.to_reg()),
                    r(*rn),
                    r(*rm)
                )
            }
            Inst::Udf { code } => alloc::format!("udf ; {code}"),
            Inst::Bkpt => "bkpt #0".to_string(),
            Inst::SequencePoint => "sequence_point".to_string(),
            Inst::TrapIf { cond, code } => {
                alloc::format!("b{} 1f ; udf ; 1: ; {code}", cond.invert().name())
            }
            Inst::LoadEx { size, rt, rn } => {
                alloc::format!("ldrex{} {}, [{}]", size.suffix(), r(rt.to_reg()), r(*rn))
            }
            Inst::StoreEx { size, rd, rt, rn } => alloc::format!(
                "strex{} {}, {}, [{}]",
                size.suffix(),
                r(rd.to_reg()),
                r(*rt),
                r(*rn)
            ),
            Inst::Barrier { op } => op.name().to_string(),
            Inst::AtomicRmw {
                op,
                size,
                rd,
                addr,
                operand,
                ..
            } => alloc::format!(
                "atomic_rmw.{op:?}{} {}, [{}], {}",
                size.suffix(),
                r(rd.to_reg()),
                r(*addr),
                r(*operand)
            ),
            Inst::AtomicCas {
                size,
                rd,
                addr,
                expected,
                new,
                ..
            } => alloc::format!(
                "atomic_cas{} {}, [{}], {}, {}",
                size.suffix(),
                r(rd.to_reg()),
                r(*addr),
                r(*expected),
                r(*new)
            ),
            Inst::UDivRem64 {
                q_lo,
                q_hi,
                r_lo,
                r_hi,
                d_lo,
                d_hi,
                fast,
                ..
            } => alloc::format!(
                "udivrem64{} {}, {}, {}, {}, {}, {}",
                if *fast { ".fast" } else { "" },
                r(q_lo.to_reg()),
                r(q_hi.to_reg()),
                r(r_lo.to_reg()),
                r(r_hi.to_reg()),
                r(*d_lo),
                r(*d_hi)
            ),
            Inst::AtomicRmw64 {
                op,
                rd_lo,
                rd_hi,
                addr,
                operand_lo,
                operand_hi,
                ..
            } => alloc::format!(
                "atomic_rmw.{op:?}.i64 {}, {}, [{}], {}, {}",
                r(rd_lo.to_reg()),
                r(rd_hi.to_reg()),
                r(*addr),
                r(*operand_lo),
                r(*operand_hi)
            ),
            Inst::AtomicCas64 {
                rd_lo,
                rd_hi,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                ..
            } => alloc::format!(
                "atomic_cas.i64 {}, {}, [{}], {}, {}, {}, {}",
                r(rd_lo.to_reg()),
                r(rd_hi.to_reg()),
                r(*addr),
                r(*expected_lo),
                r(*expected_hi),
                r(*new_lo),
                r(*new_hi)
            ),
            Inst::AtomicLoad64 { rd_lo, rd_hi, addr } => alloc::format!(
                "atomic_load.i64 {}, {}, [{}]",
                r(rd_lo.to_reg()),
                r(rd_hi.to_reg()),
                r(*addr)
            ),
            Inst::AtomicStore64 {
                addr,
                src_lo,
                src_hi,
                ..
            } => alloc::format!(
                "atomic_store.i64 {}, {}, [{}]",
                r(*src_lo),
                r(*src_hi),
                r(*addr)
            ),

            Inst::FpuRRR {
                op,
                size,
                rd,
                rn,
                rm,
            } => alloc::format!(
                "{}.{} {}, {}, {}",
                op.name(),
                size.suffix(),
                r(rd.to_reg()),
                r(*rn),
                r(*rm)
            ),
            Inst::FpuRRRPair { op, rd, rn, rm } => alloc::format!(
                "{}.f32x2 {}, {}, {}",
                op.name(),
                r(rd.to_reg()),
                r(*rn),
                r(*rm)
            ),
            Inst::FpuRRPair { op, rd, rm } => {
                alloc::format!("{}.f32x2 {}, {}", op.name(), r(rd.to_reg()), r(*rm))
            }
            Inst::VcvtPair {
                to_int,
                signed,
                rd,
                rm,
            } => {
                let int = if *signed { "s32" } else { "u32" };
                let (to, from) = if *to_int { (int, "f32") } else { ("f32", int) };
                alloc::format!("vcvt.{to}.{from}x2 {}, {}", r(rd.to_reg()), r(*rm))
            }
            Inst::FpuMovHiLo { rd, rm } => {
                alloc::format!("vmov.f32 {}[0], {}[1]", r(rd.to_reg()), r(*rm))
            }
            Inst::FpuInsHi { rd, ri: _, rn } => {
                alloc::format!("vmov.f32 {}[1], {}[0]", r(rd.to_reg()), r(*rn))
            }
            Inst::FpuRR { op, size, rd, rm } => alloc::format!(
                "{}.{} {}, {}",
                op.name(),
                size.suffix(),
                r(rd.to_reg()),
                r(*rm)
            ),
            Inst::FpuLoad { rd, mem, .. } => {
                alloc::format!("vldr {}, {}", r(rd.to_reg()), mem.pretty_print())
            }
            Inst::FpuStore { rt, mem, .. } => {
                alloc::format!("vstr {}, {}", r(*rt), mem.pretty_print())
            }
            Inst::MovToFpu32 { rd, rt } => {
                alloc::format!("vmov {}, {}", r(rd.to_reg()), r(*rt))
            }
            Inst::MovToFpu64 { rd, rt_lo, rt_hi } => {
                alloc::format!("vmov {}, {}, {}", r(rd.to_reg()), r(*rt_lo), r(*rt_hi))
            }
            Inst::MovFromFpu32 { rt, rm } => {
                alloc::format!("vmov {}, {}", r(rt.to_reg()), r(*rm))
            }
            Inst::MovFromFpu64 { rt_lo, rt_hi, rm } => {
                alloc::format!(
                    "vmov {}, {}, {}",
                    r(rt_lo.to_reg()),
                    r(rt_hi.to_reg()),
                    r(*rm)
                )
            }
            Inst::VcmpMrs { size, rn, rm } => {
                alloc::format!("vcmp.{} {}, {}; vmrs", size.suffix(), r(*rn), r(*rm))
            }
            Inst::VcvtFF { to_f64, rd, rm } => {
                let (dst, src) = if *to_f64 {
                    ("f64", "f32")
                } else {
                    ("f32", "f64")
                };
                alloc::format!("vcvt.{dst}.{src} {}, {}", r(rd.to_reg()), r(*rm))
            }
            Inst::VcvtToInt {
                signed,
                size,
                rd,
                rm,
            } => {
                let int = if *signed { "s32" } else { "u32" };
                alloc::format!(
                    "vcvt.{int}.{} {}, {}",
                    size.suffix(),
                    r(rd.to_reg()),
                    r(*rm)
                )
            }
            Inst::VcvtFromInt {
                signed,
                size,
                rd,
                rm,
            } => {
                let int = if *signed { "s32" } else { "u32" };
                alloc::format!(
                    "vcvt.{}.{int} {}, {}",
                    size.suffix(),
                    r(rd.to_reg()),
                    r(*rm)
                )
            }
            Inst::FpuCSel {
                cond, rd, rn, rm, ..
            } => {
                let rd = r(rd.to_reg());
                alloc::format!(
                    "vmov {rd}, {}; vmov{} {rd}, {}",
                    r(*rm),
                    cond.name(),
                    r(*rn)
                )
            }
            Inst::CmpRR { op, rn, rm } => {
                alloc::format!("{} {}, {}", op.name(), r(*rn), r(*rm))
            }
            Inst::CmpRImm { op, rn, imm } => {
                alloc::format!("{} {}, #{}", op.name(), r(*rn), *imm)
            }
            Inst::AdjustSp { amount } => {
                if *amount < 0 {
                    alloc::format!("sub sp, sp, #{}", -*amount)
                } else {
                    alloc::format!("add sp, sp, #{amount}")
                }
            }
            Inst::Store { rt, mem, kind } => {
                alloc::format!("{} {}, {}", kind.mnemonic(), r(*rt), mem.pretty_print())
            }
            Inst::Load { rt, mem, kind } => {
                alloc::format!(
                    "{} {}, {}",
                    kind.mnemonic(),
                    r(rt.to_reg()),
                    mem.pretty_print()
                )
            }
            Inst::LoadAddr { rd, mem } => {
                alloc::format!("addr {}, {}", r(rd.to_reg()), mem.pretty_print())
            }
            Inst::Push { reg_list } => alloc::format!("push {}", reglist(*reg_list)),
            Inst::Pop { reg_list } => alloc::format!("pop {}", reglist(*reg_list)),
            Inst::FpuPush { first, count } => {
                alloc::format!("vpush {{d{first}-d{}}}", first + count - 1)
            }
            Inst::FpuPop { first, count } => {
                alloc::format!("vpop {{d{first}-d{}}}", first + count - 1)
            }
            Inst::Call { info, vfp } => alloc::format!(
                "{}bl {}{}",
                pretty_print_vfp_pack(vfp.args),
                info.dest.display(None),
                pretty_print_try_call(info.try_call_info.as_ref()),
            ),
            Inst::CallInd { info, vfp } => {
                alloc::format!(
                    "{}blx {}{}",
                    pretty_print_vfp_pack(vfp.args),
                    r(info.dest),
                    pretty_print_try_call(info.try_call_info.as_ref()),
                )
            }
            Inst::ReturnCall { info, vfp } => {
                let mut s = alloc::format!(
                    "{}return_call {:?} new_stack_arg_size:{}",
                    pretty_print_vfp_pack(vfp.args),
                    info.dest,
                    info.new_stack_arg_size
                );
                for ret in &info.uses {
                    write!(&mut s, " {}={}", r(ret.vreg), r(ret.preg)).unwrap();
                }
                s
            }
            Inst::ReturnCallInd { info, vfp } => {
                let mut s = alloc::format!(
                    "{}return_call_ind {} new_stack_arg_size:{}",
                    pretty_print_vfp_pack(vfp.args),
                    r(info.dest),
                    info.new_stack_arg_size
                );
                for ret in &info.uses {
                    write!(&mut s, " {}={}", r(ret.vreg), r(ret.preg)).unwrap();
                }
                s
            }
            Inst::StackLimitJump { limit, handler } => {
                alloc::format!("cmp sp, {} ; blo {:?}", r(*limit), handler)
            }
            Inst::StackProbeLoop { limit, guard_size } => {
                alloc::format!("stack_probe_loop {}, #{guard_size}", r(*limit))
            }
            Inst::LabelAddress { dst, label } => {
                alloc::format!("label_address {}, {}", r(dst.to_reg()), label.to_string())
            }
            Inst::LoadExtName { rd, name, offset } => {
                alloc::format!("load_ext_name {}, {:?} + {}", r(rd.to_reg()), name, offset)
            }
            Inst::LoadExtNameNear { rd, name } => {
                alloc::format!("load_ext_name_near {}, {:?}", r(rd.to_reg()), name)
            }
            Inst::LoadExtNameGot { rd, name } => {
                alloc::format!("load_ext_name_got {}, {:?}", r(rd.to_reg()), name)
            }
            Inst::ElfTlsGetAddr { rd, name } => {
                alloc::format!("elf_tls_get_addr {}, {:?}", r(rd.to_reg()), name)
            }
            Inst::Jump { dest } => alloc::format!("b {}", dest.to_string()),
            Inst::BrTable { index, targets, .. } => {
                let (default, entries) = targets.split_first().unwrap();
                let entries: Vec<String> = entries.iter().map(|l| l.to_string()).collect();
                alloc::format!(
                    "br_table {} [{}] default {}",
                    r(*index),
                    entries.join(", "),
                    default.to_string()
                )
            }
            Inst::CondBr {
                cond,
                taken,
                not_taken,
            } => alloc::format!(
                "b{} {}; b {}",
                cond.name(),
                taken.to_string(),
                not_taken.to_string()
            ),
            Inst::Args { args } => {
                let mut s = "args".to_string();
                for arg in args {
                    write!(&mut s, " {}={}", r(arg.vreg.to_reg()), r(arg.preg)).unwrap();
                }
                s
            }
            Inst::Rets { rets } => {
                let mut s = "rets".to_string();
                for ret in rets {
                    write!(&mut s, " {}={}", r(ret.vreg), r(ret.preg)).unwrap();
                }
                s
            }
        }
    }
}

//=============================================================================
// Label uses (branch fixups).

/// A use of a label by an instruction, for branch fixups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelUse {
    /// A 24-bit signed PC-relative branch offset, as used by the A32 `B`/`BL`
    /// instructions. The stored immediate is the offset in units of 4 bytes,
    /// relative to the branch instruction's address plus 8 (+/-32 MiB). Longer
    /// branches use a veneer that computes the address.
    Branch26,
    /// The 25-bit signed PC-relative offset of the Thumb-2 `B.W` (encoding T4)
    /// and `BL` (T1) instructions, in units of 2 bytes, relative to the
    /// instruction's address plus 4 (+/-16 MiB). Only the offset fields are
    /// patched, so it serves both opcodes. Longer branches use a veneer that
    /// computes the address.
    T32Branch24(BranchId, BranchKind),
    /// The 21-bit signed PC-relative offset of the Thumb-2 `B<cond>.W`
    /// (encoding T3), in units of 2 bytes, relative to the instruction's
    /// address plus 4 (+/-1 MiB). Longer branches use a veneer: a `B.W`
    /// ([`LabelUse::T32Branch24`]) in an island.
    T32BranchCond20(BranchId),
    /// The 12-bit signed PC-relative offset of the 16-bit Thumb `B`
    /// (encoding T2), in units of 2 bytes, relative to the instruction's
    /// address plus 4 (+/-2 KiB).
    ///
    /// This and [`LabelUse::T32BranchCond8`] are only used where an earlier
    /// emission of the function has shown that the target is in reach (see
    /// [`BranchSizes`]). So they claim the range of the 32-bit encoding here,
    /// which keeps the buffer from emitting islands for them; `patch` checks
    /// the actual range.
    T32Branch11,
    /// The 9-bit signed PC-relative offset of the 16-bit Thumb `B<cond>`
    /// (encoding T1), in units of 2 bytes, relative to the instruction's
    /// address plus 4 (-256 to +254 bytes).
    T32BranchCond8,
    /// The entry of a `tbh` jump table with this index: the distance of the
    /// target from the start of the table, in units of 2 bytes. It only
    /// reaches forward, up to 128 KiB. Used and checked like
    /// [`LabelUse::T32Branch11`].
    T32TableEntry(u32),
    /// The A32 sequence `movw rd, #lo; movt rd, #hi; add rd, rd, pc` that
    /// computes the address of a label: the immediates hold the byte offset
    /// of the label from the `add`'s `pc` (the address of the `add` plus 8),
    /// so the whole 32-bit range is reachable. 12 bytes.
    A32LabelAddress,
    /// The T32 sequence `movw rd, #lo; movt rd, #hi; add rd, pc` computing
    /// the address of a label, relative to the `add`'s `pc` (its address plus
    /// 4), with bit 0 set so that the result can be used by `bx`. 10 bytes.
    T32LabelAddress,
}

/// The reach of a [`LabelUse::A32LabelAddress`] or [`LabelUse::T32LabelAddress`]
/// in either direction: the whole `i32` range, minus some slack.
const LABEL_ADDRESS_RANGE: CodeOffset = 0x7fff_f000;

/// A `CodeSink` collecting halfwords.
#[derive(Default)]
struct HalfwordSink(SmallVec<[u16; 2]>);

impl asm::CodeSink for HalfwordSink {
    fn put4(&mut self, _word: u32) {
        unreachable!("not a Thumb instruction")
    }
    fn put2(&mut self, half: u16) {
        self.0.push(half);
    }
}

/// A `CodeSink` collecting bytes.
#[derive(Default)]
struct ByteSink(SmallVec<[u8; 16]>);

impl asm::CodeSink for ByteSink {
    fn put4(&mut self, word: u32) {
        self.0.extend_from_slice(&word.to_le_bytes());
    }
    fn put2(&mut self, half: u16) {
        self.0.extend_from_slice(&half.to_le_bytes());
    }
}

impl MachInstLabelUse for LabelUse {
    const ALIGN: CodeOffset = 4;

    fn max_pos_range(self) -> CodeOffset {
        match self {
            // 24-bit signed immediate, scaled by 4.
            LabelUse::Branch26 => ((1 << 23) - 1) * 4,
            // 25-bit signed offset, relative to the address plus 4.
            LabelUse::T32Branch24(..) | LabelUse::T32Branch11 | LabelUse::T32TableEntry(_) => {
                (1 << 24) - 2 - 4
            }
            // 21-bit signed offset, relative to the address plus 4.
            LabelUse::T32BranchCond20(_) | LabelUse::T32BranchCond8 => (1 << 20) - 2 - 4,
            LabelUse::A32LabelAddress | LabelUse::T32LabelAddress => LABEL_ADDRESS_RANGE,
        }
    }

    fn max_neg_range(self) -> CodeOffset {
        match self {
            LabelUse::Branch26 => (1 << 23) * 4,
            LabelUse::T32Branch24(..) | LabelUse::T32Branch11 => (1 << 24) - 4,
            LabelUse::T32BranchCond20(_) | LabelUse::T32BranchCond8 => (1 << 20) - 4,
            LabelUse::T32TableEntry(_) => 0,
            LabelUse::A32LabelAddress | LabelUse::T32LabelAddress => LABEL_ADDRESS_RANGE,
        }
    }

    fn patch_size(self) -> CodeOffset {
        match self {
            LabelUse::A32LabelAddress => 12,
            LabelUse::T32LabelAddress => 10,
            LabelUse::T32Branch11 | LabelUse::T32BranchCond8 | LabelUse::T32TableEntry(_) => 2,
            _ => 4,
        }
    }

    fn patch(self, buffer: &mut [u8], use_offset: CodeOffset, label_offset: CodeOffset) {
        match self {
            LabelUse::Branch26 => {
                // The ARM PC reads as the instruction address plus 8.
                let pc_base = use_offset as i64 + 8;
                let offset = label_offset as i64 - pc_base;
                debug_assert!(offset & 0b11 == 0);
                let imm24 = ((offset >> 2) as u32) & 0x00ff_ffff;
                let insn = u32::from_le_bytes(buffer[0..4].try_into().unwrap());
                let insn = (insn & 0xff00_0000) | imm24;
                buffer[0..4].copy_from_slice(&insn.to_le_bytes());
            }
            LabelUse::A32LabelAddress => {
                // `pc` reads as the `add` (the third instruction) plus 8.
                let offset = label_offset as i64 - (use_offset as i64 + 8 + 8);
                let offset = i32::try_from(offset).unwrap() as u32;
                for (i, imm16) in [offset & 0xffff, offset >> 16].into_iter().enumerate() {
                    let at = i * 4;
                    let insn = u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap());
                    let insn = (insn & 0xfff0_f000) | ((imm16 >> 12) << 16) | (imm16 & 0xfff);
                    buffer[at..at + 4].copy_from_slice(&insn.to_le_bytes());
                }
            }
            LabelUse::T32LabelAddress => {
                // `pc` reads as the `add` (after two wide instructions) plus
                // 4. Setting bit 0 marks the result as a Thumb address.
                let offset = label_offset as i64 - (use_offset as i64 + 8 + 4);
                let offset = (i32::try_from(offset).unwrap() as u32) | 1;
                for (i, imm16) in [offset & 0xffff, offset >> 16].into_iter().enumerate() {
                    let at = i * 4;
                    let hw1 = u16::from_le_bytes(buffer[at..at + 2].try_into().unwrap());
                    let hw2 = u16::from_le_bytes(buffer[at + 2..at + 4].try_into().unwrap());
                    let (imm4, i_bit) = ((imm16 >> 12) as u16 & 0xf, (imm16 >> 11) as u16 & 1);
                    let (imm3, imm8) = ((imm16 >> 8) as u16 & 7, imm16 as u16 & 0xff);
                    let hw1 = (hw1 & 0xfbf0) | (i_bit << 10) | imm4;
                    let hw2 = (hw2 & 0x0f00) | (imm3 << 12) | imm8;
                    buffer[at..at + 2].copy_from_slice(&hw1.to_le_bytes());
                    buffer[at + 2..at + 4].copy_from_slice(&hw2.to_le_bytes());
                }
            }
            LabelUse::T32Branch24(..) | LabelUse::T32BranchCond20(_) => {
                // The Thumb PC reads as the instruction address plus 4.
                let offset = label_offset as i64 - (use_offset as i64 + 4);
                let offset = i32::try_from(offset).unwrap();
                // Encode the offset with the crate and merge the offset
                // fields into the existing instruction, keeping its opcode
                // (and, for `B<cond>`, its condition).
                let mut sink = HalfwordSink::default();
                let (hw1_keep, hw2_keep) = if let LabelUse::T32Branch24(..) = self {
                    asm::branch::B { offset }.encode(asm::Mode::T32, &mut sink);
                    (0xf800, 0xd000)
                } else {
                    asm::branch::BCond {
                        cond: asm::Cond::Eq,
                        offset,
                    }
                    .encode(asm::Mode::T32, &mut sink);
                    (0xfbc0, 0xd000)
                };
                let [new1, new2] = sink.0[..] else {
                    unreachable!("a wide Thumb branch is two halfwords")
                };
                let old1 = u16::from_le_bytes(buffer[0..2].try_into().unwrap());
                let old2 = u16::from_le_bytes(buffer[2..4].try_into().unwrap());
                let hw1 = (old1 & hw1_keep) | (new1 & !hw1_keep);
                let hw2 = (old2 & hw2_keep) | (new2 & !hw2_keep);
                buffer[0..2].copy_from_slice(&hw1.to_le_bytes());
                buffer[2..4].copy_from_slice(&hw2.to_le_bytes());
            }
            LabelUse::T32Branch11 | LabelUse::T32BranchCond8 => {
                let offset = label_offset as i64 - (use_offset as i64 + 4);
                let offset = i32::try_from(offset).unwrap();
                // As above; the crate panics if the offset doesn't fit.
                let mut sink = HalfwordSink::default();
                let keep = if self == LabelUse::T32Branch11 {
                    asm::branch::BShort { offset }.encode(asm::Mode::T32, &mut sink);
                    0xf800
                } else {
                    asm::branch::BCondShort {
                        cond: asm::Cond::Eq,
                        offset,
                    }
                    .encode(asm::Mode::T32, &mut sink);
                    0xff00
                };
                let old = u16::from_le_bytes(buffer[0..2].try_into().unwrap());
                let new = (old & keep) | (sink.0[0] & !keep);
                buffer[0..2].copy_from_slice(&new.to_le_bytes());
            }
            LabelUse::T32TableEntry(index) => {
                let table = use_offset - 2 * index;
                let entry = u16::try_from((label_offset - table) / 2).unwrap();
                buffer[0..2].copy_from_slice(&entry.to_le_bytes());
            }
        }
    }

    fn supports_veneer(self) -> bool {
        matches!(
            self,
            LabelUse::Branch26 | LabelUse::T32Branch24(..) | LabelUse::T32BranchCond20(_)
        )
    }

    fn veneer_size(self) -> CodeOffset {
        match self {
            LabelUse::Branch26 => 16,
            LabelUse::T32Branch24(..) => 12,
            LabelUse::T32BranchCond20(_) => 4,
            _ => unreachable!("{self:?} has no veneer"),
        }
    }

    fn worst_case_veneer_size() -> CodeOffset {
        16
    }

    fn generate_veneer(
        self,
        buffer: &mut [u8],
        veneer_offset: CodeOffset,
    ) -> (CodeOffset, LabelUse) {
        let mut sink = ByteSink::default();
        let kind = match self {
            // An unconditional `b.w`, which has a longer range.
            LabelUse::T32BranchCond20(_) => {
                asm::branch::B { offset: 0 }.encode(asm::Mode::T32, &mut sink);
                LabelUse::T32Branch24(BranchId::FIXED, BranchKind::Always)
            }
            // Compute the address in `ip`: the register allocator doesn't use
            // it, and the ABI allows such veneers to change it in calls.
            LabelUse::Branch26 | LabelUse::T32Branch24(..) => {
                let (mode, kind) = match self {
                    LabelUse::Branch26 => (asm::Mode::A32, LabelUse::A32LabelAddress),
                    _ => (asm::Mode::T32, LabelUse::T32LabelAddress),
                };
                let ip = asm::Gpr(12);
                asm::mov::Movw { rd: ip, imm16: 0 }.encode(mode, &mut sink);
                asm::mov::Movt { rd: ip, imm16: 0 }.encode(mode, &mut sink);
                asm::dp::AddPc { rd: ip }.encode(mode, &mut sink);
                asm::branch::Bx { rm: ip }.encode(mode, &mut sink);
                kind
            }
            _ => unreachable!("{self:?} has no veneer"),
        };
        buffer.copy_from_slice(&sink.0);
        (veneer_offset, kind)
    }

    fn from_reloc(reloc: Reloc, _addend: Addend) -> Option<LabelUse> {
        match reloc {
            Reloc::Arm32Call => Some(LabelUse::Branch26),
            Reloc::Arm32ThumbCall => {
                Some(LabelUse::T32Branch24(BranchId::FIXED, BranchKind::Always))
            }
            Reloc::Arm32PCRelAddr => Some(LabelUse::A32LabelAddress),
            Reloc::Arm32ThumbPCRelAddr => Some(LabelUse::T32LabelAddress),
            _ => None,
        }
    }
}

/// The `; b <continuation>; catch [...]` suffix of a `try_call`.
fn pretty_print_try_call(info: Option<&TryCallInfo>) -> String {
    match info {
        Some(info) => alloc::format!(
            "; b {:?}; catch [{}]",
            info.continuation,
            info.pretty_print_dests()
        ),
        None => String::new(),
    }
}

/// The moves of a call's float arguments into their AAPCS-VFP registers, as
/// printed before the call itself (see [`VfpArgs`]).
fn pretty_print_vfp_pack(vfp: VfpArgs) -> String {
    let mut s = String::new();
    for m in vfp.moves().iter().filter(|m| !m.is_nop()) {
        if m.is_f64 {
            let _ = write!(s, "vmov.f64 d{}, d{} ; ", m.target_s / 2, m.staging);
        } else {
            let _ = write!(s, "vmov.f32 s{}, s{} ; ", m.target_s, 2 * m.staging);
        }
    }
    s
}
