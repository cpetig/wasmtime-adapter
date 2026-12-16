//! arm32 (A32) ISA: binary code emission.

use crate::binemit::Reloc;
use crate::ir::AtomicRmwOp;
use crate::isa::arm32::inst::*;
use crate::settings;
use asm::dp::DpOp;
use asm::{DReg, FReg, Gpr, SReg};
use cranelift_assembler_arm32 as asm;
use cranelift_control::ControlPlane;

/// Information carried along during emission, derived from the shared and ISA
/// flags.
pub struct EmitInfo {
    #[expect(dead_code, reason = "may be used once more instructions are added")]
    shared_flags: settings::Flags,
    #[expect(dead_code, reason = "may be used once more instructions are added")]
    isa_flags: super::super::settings::Flags,
}

impl EmitInfo {
    pub(crate) fn new(
        shared_flags: settings::Flags,
        isa_flags: super::super::settings::Flags,
    ) -> Self {
        Self {
            shared_flags,
            isa_flags,
        }
    }
}

/// State carried between emissions of a sequence of instructions.
#[derive(Default, Clone, Debug)]
pub struct EmitState {
    /// Tracks user stack maps for safepoint instructions.
    stack_maps: StackMapEmitter<Inst>,
    /// Only used during fuzz-testing.
    ctrl_plane: ControlPlane,
    frame_layout: FrameLayout,
    post_call_debug_tag_offset: Option<CodeOffset>,
    /// The AAPCS-VFP layout of this function's own float arguments.
    vfp_args: VfpArgs,
}

impl MachInstEmitState<Inst> for EmitState {
    fn new(
        abi: &Callee<crate::isa::arm32::abi::Arm32MachineDeps>,
        ctrl_plane: ControlPlane,
    ) -> Self {
        EmitState {
            stack_maps: StackMapEmitter::default(),
            ctrl_plane,
            frame_layout: abi.frame_layout().clone(),
            post_call_debug_tag_offset: None,
            vfp_args: VfpArgs::from_params(&abi.signature().params),
        }
    }

    fn stack_map_emitter(&mut self) -> &mut StackMapEmitter<Inst> {
        &mut self.stack_maps
    }

    fn ctrl_plane_mut(&mut self) -> &mut ControlPlane {
        &mut self.ctrl_plane
    }

    fn take_ctrl_plane(self) -> ControlPlane {
        self.ctrl_plane
    }

    fn frame_layout(&self) -> &FrameLayout {
        &self.frame_layout
    }

    fn post_call_debug_tag_offset_mut(&mut self) -> &mut Option<CodeOffset> {
        &mut self.post_call_debug_tag_offset
    }
}

/// A `CodeSink` writing into the machine-code buffer.
struct BufSink<'a, 'b>(&'a mut MachBuffers<'b, Inst>);

impl asm::CodeSink for BufSink<'_, '_> {
    fn put4(&mut self, word: u32) {
        for b in word.to_le_bytes() {
            self.0.put1(b);
        }
    }
    fn put2(&mut self, half: u16) {
        for b in half.to_le_bytes() {
            self.0.put1(b);
        }
    }
}

/// Encode one A32 instruction into the buffer.
fn put(sink: &mut MachBuffers<Inst>, inst: impl asm::Encode) {
    inst.encode(asm::Mode::A32, &mut BufSink(sink));
}

/// The A32 machine word of an instruction.
fn word_of(inst: impl asm::Encode) -> u32 {
    let mut sink = asm::WordSink::default();
    inst.encode(asm::Mode::A32, &mut sink);
    sink.word
}

/// Emit a raw 32-bit data word (a literal or placeholder).
fn put_u32(sink: &mut MachBuffers<Inst>, word: u32) {
    asm::CodeSink::put4(&mut BufSink(sink), word);
}

/// The core register of a real register.
fn machreg_to_gpr(reg: Reg) -> Gpr {
    Gpr(reg.to_real_reg().unwrap().hw_enc() & 0xf)
}

/// The hardware number (0-15) of a VFP register's D register. An f32 lives in
/// the low S-half of its D register.
fn vfp_num(reg: Reg) -> u8 {
    reg.to_real_reg().unwrap().hw_enc() & 0xf
}

fn machreg_to_sreg(reg: Reg) -> SReg {
    SReg(2 * vfp_num(reg))
}

fn machreg_to_dreg(reg: Reg) -> DReg {
    DReg(vfp_num(reg))
}

/// A VFP register viewed with the given precision.
fn machreg_to_freg(reg: Reg, size: FpuSize) -> FReg {
    match size {
        FpuSize::F32 => FReg::S(machreg_to_sreg(reg)),
        FpuSize::F64 => FReg::D(machreg_to_dreg(reg)),
    }
}

/// `add`/`sub sp, sp, #imm`.
fn sp_adjust(amount: i32) -> asm::dp::DpImm {
    let (op, mag) = if amount < 0 {
        (ALUOp::Sub, amount.unsigned_abs())
    } else {
        (ALUOp::Add, amount as u32)
    };
    let imm12 =
        encode_rotated_imm(mag).expect("arm32 sp adjust not encodable as a single immediate");
    asm::dp::DpImm {
        op: op.to_asm(),
        s: false,
        rd: Gpr::SP,
        rn: Gpr::SP,
        imm: decode_rotated_imm(imm12),
    }
}

/// Common post-call sequence: record the safepoint/call site, pop callee stack
/// args, and load any stack-carried return values.
fn emit_call_epilogue<T>(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    info: &crate::machinst::CallInfo<T>,
) {
    use crate::isa::arm32::abi::Arm32MachineDeps;
    use crate::machinst::ABIMachineSpec;

    if let Some(s) = state.stack_maps.take(sink) {
        let offset = sink.cur_offset();
        state.stack_maps.push(sink, &state.frame_layout, offset, s);
    }
    sink.add_call_site();
    state.post_call_debug_tag_offset = Some(sink.cur_offset());

    let callee_pop_size = i32::try_from(info.callee_pop_size).unwrap();
    if callee_pop_size > 0 {
        for inst in Arm32MachineDeps::gen_sp_reg_adjust(-callee_pop_size) {
            inst.emit(sink, emit_info, state);
        }
    }

    info.emit_retval_loads::<Arm32MachineDeps, _, _>(
        state.frame_layout().stackslots_size,
        |inst| inst.emit(sink, emit_info, state),
        |_needed_space| None,
    );
}

/// Moves a call's float arguments from their staging registers into their
/// AAPCS-VFP registers, in increasing order (see `VfpArgs`).
fn emit_vfp_pack(sink: &mut MachBuffers<Inst>, vfp: VfpArgs) {
    for m in vfp.moves().iter().filter(|m| !m.is_nop()) {
        let (d, m) = vfp_move_regs(m);
        put(
            sink,
            asm::vfp::Vfp2 {
                op: asm::vfp::Vfp2Op::Vmov,
                d,
                m,
            },
        );
    }
}

/// Moves a function's incoming float arguments from their AAPCS-VFP registers
/// into their staging registers, in decreasing order (see `VfpArgs`).
fn emit_vfp_unpack(sink: &mut MachBuffers<Inst>, vfp: VfpArgs) {
    for m in vfp.moves().iter().rev().filter(|m| !m.is_nop()) {
        let (d, m) = vfp_move_regs(m);
        put(
            sink,
            asm::vfp::Vfp2 {
                op: asm::vfp::Vfp2Op::Vmov,
                d: m,
                m: d,
            },
        );
    }
}

/// The (AAPCS-VFP, staging) registers of a float argument.
fn vfp_move_regs(m: &VfpArgMove) -> (FReg, FReg) {
    if m.is_f64 {
        (FReg::D(DReg(m.target_s / 2)), FReg::D(DReg(m.staging)))
    } else {
        (FReg::S(SReg(m.target_s)), FReg::S(SReg(2 * m.staging)))
    }
}

impl MachInstEmit for Inst {
    type State = EmitState;
    type Info = EmitInfo;

    fn emit(&self, sink: &mut MachBuffers<Inst>, emit_info: &Self::Info, state: &mut EmitState) {
        let start = sink.cur_offset();
        match self {
            Inst::Nop0 => {}
            Inst::Nop4 => put(sink, asm::dp::Nop),
            Inst::Ret => put(sink, asm::branch::Bx { rm: Gpr::LR }),

            Inst::MovImm { rd, imm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    asm::mov::Movw {
                        rd: rd,
                        imm16: (imm & 0xffff) as u32,
                    },
                );
                if imm >> 16 != 0 {
                    put(
                        sink,
                        asm::mov::Movt {
                            rd: rd,
                            imm16: (imm >> 16) as u32,
                        },
                    );
                }
            }
            Inst::MovRotImm { rd, imm12 } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    asm::dp::DpImm {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        imm: decode_rotated_imm(*imm12),
                    },
                );
            }
            Inst::MvnRotImm { rd, imm12 } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    asm::dp::DpImm {
                        op: asm::dp::DpOp::Mvn,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        imm: decode_rotated_imm(*imm12),
                    },
                );
            }
            Inst::Movw { rd, imm16 } => {
                put(
                    sink,
                    asm::mov::Movw {
                        rd: machreg_to_gpr(rd.to_reg()),
                        imm16: *imm16,
                    },
                );
            }
            Inst::Movt { rd, imm16 } => {
                put(
                    sink,
                    asm::mov::Movt {
                        rd: machreg_to_gpr(rd.to_reg()),
                        imm16: *imm16,
                    },
                );
            }
            Inst::MovReg { rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::MvnReg { rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mvn,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }

            Inst::AluRRR { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: false,
                        rd: rd,
                        rn: rn,
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::AluRRImm { op, rd, rn, imm12 } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::dp::DpImm {
                        op: op.to_asm(),
                        s: false,
                        rd: rd,
                        rn: rn,
                        imm: decode_rotated_imm(*imm12),
                    },
                );
            }
            Inst::AluRRRFlags { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: true,
                        rd: rd,
                        rn: rn,
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::ShiftImm { op, rd, rm, amount } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        shift: asm::dp::Shift {
                            kind: op.to_asm(),
                            amount: *amount,
                        },
                    },
                );
            }
            Inst::ShiftReg { op, rd, rm, rs } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                let rs = machreg_to_gpr(*rs);
                put(
                    sink,
                    asm::dp::DpRegShiftedReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        kind: op.to_asm(),
                        rs: rs,
                    },
                );
            }
            Inst::Mul { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::mul::Mul {
                        rd: rd,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Mla { rd, rn, rm, ra } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                let ra = machreg_to_gpr(*ra);
                put(
                    sink,
                    asm::mul::Mla {
                        rd: rd,
                        rn: rn,
                        rm: rm,
                        ra: ra,
                    },
                );
            }
            Inst::Umull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::mul::Mull {
                        signed: false,
                        rd_lo: rd_lo,
                        rd_hi: rd_hi,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Smull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::mul::Mull {
                        signed: true,
                        rd_lo: rd_lo,
                        rd_hi: rd_hi,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Umlal {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::mul::Mlal {
                        signed: false,
                        rd_lo: rd_lo,
                        rd_hi: rd_hi,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Smlal {
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::mul::Mlal {
                        signed: true,
                        rd_lo: rd_lo,
                        rd_hi: rd_hi,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Mls { rd, rn, rm, ra } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                let ra = machreg_to_gpr(*ra);
                put(
                    sink,
                    asm::mul::Mls {
                        rd: rd,
                        rn: rn,
                        rm: rm,
                        ra: ra,
                    },
                );
            }
            Inst::SDiv { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::div::Div {
                        signed: true,
                        rd: rd,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::UDiv { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::div::Div {
                        signed: false,
                        rd: rd,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::BitRR { op, rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::bits::BitUnary {
                        op: op.to_asm(),
                        rd: rd,
                        rm: rm,
                    },
                );
            }
            Inst::ExtRR { op, rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::ext::Extend {
                        op: op.to_asm(),
                        rd: rd,
                        rm: rm,
                    },
                );
            }
            Inst::CSel { cond, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                // Default to the "false" value, then conditionally overwrite.
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    asm::dp::MovRegCond {
                        cond: cond.to_asm(),
                        rd: rd,
                        rm: rn,
                    },
                );
            }
            Inst::Bfc { rd, lsb, width } => {
                let rd = machreg_to_gpr(rd.to_reg());
                put(
                    sink,
                    asm::bits::Bfc {
                        rd: rd,
                        lsb: *lsb,
                        width: *width,
                    },
                );
            }
            Inst::Bfi { rd, rn, lsb, width } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::bits::Bfi {
                        rd: rd,
                        rn: rn,
                        lsb: *lsb,
                        width: *width,
                    },
                );
            }
            Inst::Bfx {
                op,
                rd,
                rn,
                lsb,
                width,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::bits::Bfx {
                        op: op.to_asm(),
                        rd: rd,
                        rn: rn,
                        lsb: *lsb,
                        width: *width,
                    },
                );
            }
            Inst::QAlu { op, rd, rm, rn } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::sat::Qarith {
                        op: op.to_asm(),
                        rd,
                        rm,
                        rn,
                    },
                );
            }
            Inst::Sat {
                op,
                rd,
                sat_bits,
                rm,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::sat::Sat {
                        op: op.to_asm(),
                        rd: rd,
                        sat_bits: *sat_bits,
                        rm: rm,
                    },
                );
            }
            Inst::ParAlu { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::parallel::ParallelAddSub {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::ExtAdd { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::ext::ExtendAdd {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::DspMul3 { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dsp::Dsp3 {
                        op: op.to_asm(),
                        rd: rd,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::DspMul4 { op, rd, rn, rm, ra } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                let ra = machreg_to_gpr(*ra);
                put(
                    sink,
                    asm::dsp::Dsp4 {
                        op: op.to_asm(),
                        rd: rd,
                        rn: rn,
                        rm: rm,
                        ra: ra,
                    },
                );
            }
            Inst::DspMulL {
                op,
                rd_lo,
                rd_hi,
                rn,
                rm,
            } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                let rd_hi = machreg_to_gpr(rd_hi.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dsp::DspLong {
                        op: op.to_asm(),
                        rd_lo: rd_lo,
                        rd_hi: rd_hi,
                        rn: rn,
                        rm: rm,
                    },
                );
            }
            Inst::Sel { rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(sink, asm::bits::Sel { rd, rn, rm });
            }
            Inst::Pkh { op, rd, rn, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::bits::Pkh {
                        op: op.to_asm(),
                        rd,
                        rn,
                        rm,
                    },
                );
            }
            Inst::Rrx { rd, rm } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: rd,
                        rn: Gpr(0),
                        rm: rm,
                        shift: asm::dp::Shift::RRX,
                    },
                );
            }
            Inst::Udf { code } => {
                sink.add_trap(*code);
                put(sink, asm::dp::Udf { imm16: 0 });
            }
            Inst::TrapIf { cond, code } => {
                // Branch over the trap when the condition does not hold.
                let skip = sink.get_label();
                let cur = sink.cur_offset();
                sink.use_label_at_offset(cur, skip, LabelUse::Branch26);
                put(
                    sink,
                    asm::branch::BCond {
                        cond: cond.invert().to_asm(),
                        offset: 0,
                    },
                );
                sink.add_trap(*code);
                put(sink, asm::dp::Udf { imm16: 0 });
                sink.bind_label(skip, state.ctrl_plane_mut());
            }
            Inst::LdmStm {
                load,
                rn,
                writeback,
                reg_list,
            } => {
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::mem::LdmStm {
                        load: *load,
                        rn: rn,
                        writeback: *writeback,
                        reg_list: (*reg_list) as u16,
                    },
                );
            }
            Inst::LoadEx {
                acquire,
                size,
                rt,
                rn,
            } => {
                let rt = machreg_to_gpr(rt.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::sync::LoadEx {
                        acquire: *acquire,
                        size: size.to_asm(),
                        rt: rt,
                        rn: rn,
                    },
                );
            }
            Inst::StoreEx {
                release,
                size,
                rd,
                rt,
                rn,
            } => {
                let rd = machreg_to_gpr(rd.to_reg());
                let rt = machreg_to_gpr(*rt);
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::sync::StoreEx {
                        release: *release,
                        size: size.to_asm(),
                        rd: rd,
                        rt: rt,
                        rn: rn,
                    },
                );
            }
            Inst::LoadAcq { size, rt, rn } => {
                let rt = machreg_to_gpr(rt.to_reg());
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::sync::Lda {
                        size: size.to_asm(),
                        rt: rt,
                        rn: rn,
                    },
                );
            }
            Inst::StoreRel { size, rt, rn } => {
                let rt = machreg_to_gpr(*rt);
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::sync::Stl {
                        size: size.to_asm(),
                        rt: rt,
                        rn: rn,
                    },
                );
            }
            Inst::Barrier { op } => put(sink, asm::sync::Barrier { op: op.to_asm() }),
            Inst::AtomicRmw {
                op,
                size,
                rd,
                addr,
                operand,
                tmp1,
                tmp2,
            } => emit_atomic_rmw(
                sink,
                state,
                *op,
                *size,
                machreg_to_gpr(rd.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*operand),
                machreg_to_gpr(tmp1.to_reg()),
                machreg_to_gpr(tmp2.to_reg()),
            ),
            Inst::AtomicCas {
                size,
                rd,
                addr,
                expected,
                new,
                tmp,
            } => emit_atomic_cas(
                sink,
                state,
                *size,
                machreg_to_gpr(rd.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*expected),
                machreg_to_gpr(*new),
                machreg_to_gpr(tmp.to_reg()),
            ),
            Inst::AtomicRmw64 {
                op,
                rd_lo,
                rd_hi,
                addr,
                operand_lo,
                operand_hi,
                tmp_new_lo,
                tmp_new_hi,
                tmp_res,
            } => emit_atomic_rmw64(
                sink,
                state,
                *op,
                machreg_to_gpr(rd_lo.to_reg()),
                machreg_to_gpr(rd_hi.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*operand_lo),
                machreg_to_gpr(*operand_hi),
                machreg_to_gpr(tmp_new_lo.to_reg()),
                machreg_to_gpr(tmp_new_hi.to_reg()),
                machreg_to_gpr(tmp_res.to_reg()),
            ),
            Inst::AtomicCas64 {
                rd_lo,
                rd_hi,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                tmp_res,
            } => emit_atomic_cas64(
                sink,
                state,
                machreg_to_gpr(rd_lo.to_reg()),
                machreg_to_gpr(rd_hi.to_reg()),
                machreg_to_gpr(*addr),
                machreg_to_gpr(*expected_lo),
                machreg_to_gpr(*expected_hi),
                machreg_to_gpr(*new_lo),
                machreg_to_gpr(*new_hi),
                machreg_to_gpr(tmp_res.to_reg()),
            ),
            Inst::AtomicLoad64 { rd_lo, rd_hi, addr } => {
                let rd_lo = machreg_to_gpr(rd_lo.to_reg());
                debug_assert_eq!(machreg_to_gpr(rd_hi.to_reg()).0, rd_lo.0 + 1);
                let addr = machreg_to_gpr(*addr);
                // ldaexd rd_lo, rd_hi, [addr]; clrex
                put(
                    sink,
                    asm::sync::LoadEx {
                        acquire: true,
                        size: asm::sync::Size::DWord,
                        rt: rd_lo,
                        rn: addr,
                    },
                );
                put(
                    sink,
                    asm::sync::Barrier {
                        op: asm::sync::BarrierOp::Clrex,
                    },
                );
            }
            Inst::AtomicStore64 {
                addr,
                src_lo,
                src_hi,
                scratch_lo,
                scratch_hi,
                tmp_res,
            } => emit_atomic_store64(
                sink,
                state,
                machreg_to_gpr(*addr),
                machreg_to_gpr(*src_lo),
                machreg_to_gpr(*src_hi),
                machreg_to_gpr(scratch_lo.to_reg()),
                machreg_to_gpr(scratch_hi.to_reg()),
                machreg_to_gpr(tmp_res.to_reg()),
            ),

            Inst::FpuRRR {
                op,
                size,
                rd,
                rn,
                rm,
            } => {
                put(
                    sink,
                    asm::vfp::Vfp3 {
                        op: op.to_asm(),
                        d: machreg_to_freg(rd.to_reg(), *size),
                        n: machreg_to_freg(*rn, *size),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::FpuRR { op, size, rd, rm } => {
                put(
                    sink,
                    asm::vfp::Vfp2 {
                        op: op.to_asm(),
                        d: machreg_to_freg(rd.to_reg(), *size),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::FpuLoad { size, rd, mem } => {
                let d = machreg_to_freg(rd.to_reg(), *size);
                let (rn, offset) = resolve_fpu_amode(mem, state);
                put(sink, asm::vfp::Vldr { d, rn, offset });
            }
            Inst::FpuStore { size, rt, mem } => {
                let d = machreg_to_freg(*rt, *size);
                let (rn, offset) = resolve_fpu_amode(mem, state);
                put(sink, asm::vfp::Vstr { d, rn, offset });
            }
            Inst::MovToFpu32 { rd, rt } => {
                let sn = machreg_to_sreg(rd.to_reg());
                let rt = machreg_to_gpr(*rt);
                put(sink, asm::vfp::VmovToS { sn, rt });
            }
            Inst::MovToFpu64 { rd, rt_lo, rt_hi } => {
                let dm = machreg_to_dreg(rd.to_reg());
                let rt = machreg_to_gpr(*rt_lo);
                let rt2 = machreg_to_gpr(*rt_hi);
                put(sink, asm::vfp::VmovToD { dm, rt, rt2 });
            }
            Inst::MovFromFpu32 { rt, rm } => {
                let rt = machreg_to_gpr(rt.to_reg());
                let sn = machreg_to_sreg(*rm);
                put(sink, asm::vfp::VmovFromS { rt, sn });
            }
            Inst::MovFromFpu64 { rt_lo, rt_hi, rm } => {
                let rt = machreg_to_gpr(rt_lo.to_reg());
                let rt2 = machreg_to_gpr(rt_hi.to_reg());
                let dm = machreg_to_dreg(*rm);
                put(sink, asm::vfp::VmovFromD { rt, rt2, dm });
            }
            Inst::VcmpMrs { size, rn, rm } => {
                let d = machreg_to_freg(*rn, *size);
                let m = machreg_to_freg(*rm, *size);
                put(sink, asm::vfp::Vcmp { d, m });
                put(sink, asm::vfp::VmrsApsr);
            }
            Inst::VcvtFF { to_f64, rd, rm } => {
                if *to_f64 {
                    put(
                        sink,
                        asm::vfp::VcvtF32ToF64 {
                            d: machreg_to_dreg(rd.to_reg()),
                            m: machreg_to_sreg(*rm),
                        },
                    );
                } else {
                    put(
                        sink,
                        asm::vfp::VcvtF64ToF32 {
                            d: machreg_to_sreg(rd.to_reg()),
                            m: machreg_to_dreg(*rm),
                        },
                    );
                }
            }
            Inst::VcvtToInt {
                signed,
                size,
                rd,
                rm,
            } => {
                put(
                    sink,
                    asm::vfp::VcvtToInt {
                        signed: *signed,
                        d: machreg_to_sreg(rd.to_reg()),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::VcvtFromInt {
                signed,
                size,
                rd,
                rm,
            } => {
                put(
                    sink,
                    asm::vfp::VcvtFromInt {
                        signed: *signed,
                        d: machreg_to_freg(rd.to_reg(), *size),
                        m: machreg_to_sreg(*rm),
                    },
                );
            }
            Inst::FpuCSel { cond, rd, rn, rm } => {
                let rd = machreg_to_dreg(rd.to_reg());
                let rn = machreg_to_dreg(*rn);
                let rm = machreg_to_dreg(*rm);
                // Default to `if_false`, then conditionally overwrite.
                put(
                    sink,
                    asm::vfp::Vfp2 {
                        op: asm::vfp::Vfp2Op::Vmov,
                        d: FReg::D(rd),
                        m: FReg::D(rm),
                    },
                );
                put(
                    sink,
                    asm::vfp::VmovF64Cond {
                        cond: cond.to_asm(),
                        d: rd,
                        m: rn,
                    },
                );
            }
            Inst::FpuMinMax {
                max,
                size,
                rd,
                rn,
                rm,
            } => {
                put(
                    sink,
                    asm::vfp::VminmaxNm {
                        max: *max,
                        d: machreg_to_freg(rd.to_reg(), *size),
                        n: machreg_to_freg(*rn, *size),
                        m: machreg_to_freg(*rm, *size),
                    },
                );
            }
            Inst::CmpRR { op, rn, rm } => {
                let rn = machreg_to_gpr(*rn);
                let rm = machreg_to_gpr(*rm);
                put(
                    sink,
                    asm::dp::DpReg {
                        op: op.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: rn,
                        rm: rm,
                        shift: asm::dp::Shift::NONE,
                    },
                );
            }
            Inst::CmpRImm { op, rn, imm12 } => {
                let rn = machreg_to_gpr(*rn);
                put(
                    sink,
                    asm::dp::DpImm {
                        op: op.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: rn,
                        imm: decode_rotated_imm(*imm12),
                    },
                );
            }

            Inst::AdjustSp { amount } => put(sink, sp_adjust(*amount)),

            Inst::Load { rt, mem, kind } => {
                let rt = machreg_to_gpr(rt.to_reg());
                emit_load_store(sink, rt, mem, state, LoadStore::Load(*kind));
            }
            Inst::Store { rt, mem, kind } => {
                let rt = machreg_to_gpr(*rt);
                emit_load_store(sink, rt, mem, state, LoadStore::Store(*kind));
            }

            Inst::Push { reg_list } => put(
                sink,
                asm::mem::Push {
                    reg_list: (*reg_list) as u16,
                },
            ),
            Inst::Pop { reg_list } => put(
                sink,
                asm::mem::Pop {
                    reg_list: (*reg_list) as u16,
                },
            ),

            Inst::Call { info, vfp } => {
                emit_vfp_pack(sink, *vfp);
                sink.add_reloc(Reloc::Arm32Call, &info.dest, 0);
                put(sink, asm::branch::Bl { offset: 0 });
                emit_call_epilogue(sink, emit_info, state, info);
            }
            Inst::CallInd { info, vfp } => {
                emit_vfp_pack(sink, *vfp);
                let rm = machreg_to_gpr(info.dest);
                put(sink, asm::branch::Blx { rm: rm });
                emit_call_epilogue(sink, emit_info, state, info);
            }
            Inst::LoadExtName { rd, name, offset } => {
                let rd = machreg_to_gpr(rd.to_reg());
                // `ldr rd, [pc]` reads `pc` as this instruction's address + 8,
                // i.e. the inline literal placed two slots ahead.
                put(
                    sink,
                    asm::mem::LdrImm {
                        byte: false,
                        rt: rd,
                        rn: Gpr::PC,
                        offset: 0,
                    },
                );
                // `b .+8` branches over the literal (its `pc` is already the
                // instruction just past the `.word`, so the offset is 0).
                put(sink, asm::branch::B { offset: 0 });
                // The literal: the symbol's absolute address plus `offset`,
                // supplied by the linker via an `Abs4` (32-bit absolute) reloc.
                sink.add_reloc(Reloc::Abs4, name.as_ref(), *offset);
                put_u32(sink, 0);
            }

            Inst::Jump { dest } => {
                let cur = sink.cur_offset();
                sink.use_label_at_offset(cur, *dest, LabelUse::Branch26);
                let cur = sink.cur_offset();
                sink.add_uncond_branch(cur, cur + 4, *dest);
                put(sink, asm::branch::B { offset: 0 });
            }
            Inst::BrTable {
                index,
                tmp,
                targets,
            } => {
                let (default, entries) = targets.split_first().unwrap();
                let index = machreg_to_gpr(*index);
                let n = entries.len() as u32;

                // Bounds check: branch to the default block if `index >=u n`.
                if let Some(imm12) = encode_rotated_imm(n) {
                    put(
                        sink,
                        asm::dp::DpImm {
                            op: CmpOp::Cmp.to_asm(),
                            s: true,
                            rd: Gpr(0),
                            rn: index,
                            imm: decode_rotated_imm(imm12),
                        },
                    );
                } else {
                    let tmp = machreg_to_gpr(tmp.to_reg());
                    put(
                        sink,
                        asm::mov::Movw {
                            rd: tmp,
                            imm16: n & 0xffff,
                        },
                    );
                    if n >> 16 != 0 {
                        put(
                            sink,
                            asm::mov::Movt {
                                rd: tmp,
                                imm16: n >> 16,
                            },
                        );
                    }
                    put(
                        sink,
                        asm::dp::DpReg {
                            op: CmpOp::Cmp.to_asm(),
                            s: true,
                            rd: Gpr(0),
                            rn: index,
                            rm: tmp,
                            shift: asm::dp::Shift::NONE,
                        },
                    );
                }
                let cur = sink.cur_offset();
                sink.use_label_at_offset(cur, *default, LabelUse::Branch26);
                put(
                    sink,
                    asm::branch::BCond {
                        cond: Cond::Hs.to_asm(),
                        offset: 0,
                    },
                );

                // Jump into the inline table: `pc` reads as this instruction's
                // address + 8, so the table begins one slot after the filler.
                put(
                    sink,
                    asm::dp::DpReg {
                        op: DpOp::Add,
                        s: false,
                        rd: Gpr::PC,
                        rn: Gpr::PC,
                        rm: index,
                        shift: asm::dp::Shift {
                            kind: asm::dp::ShiftKind::Lsl,
                            amount: 2,
                        },
                    },
                ); // add pc, pc, index, lsl #2
                put(sink, asm::dp::Nop); // nop (filler)
                for target in entries {
                    let cur = sink.cur_offset();
                    sink.use_label_at_offset(cur, *target, LabelUse::Branch26);
                    put(sink, asm::branch::B { offset: 0 });
                }
            }
            Inst::CondBr {
                cond,
                taken,
                not_taken,
            } => {
                // Conditional branch to `taken`.
                let inverted = word_of(asm::branch::BCond {
                    cond: cond.invert().to_asm(),
                    offset: 0,
                })
                .to_le_bytes();
                let cur = sink.cur_offset();
                sink.use_label_at_offset(cur, *taken, LabelUse::Branch26);
                let cur = sink.cur_offset();
                sink.add_cond_branch(cur, cur + 4, *taken, &inverted);
                put(
                    sink,
                    asm::branch::BCond {
                        cond: cond.to_asm(),
                        offset: 0,
                    },
                );
                // Unconditional branch to `not_taken`.
                let cur = sink.cur_offset();
                sink.use_label_at_offset(cur, *not_taken, LabelUse::Branch26);
                let cur = sink.cur_offset();
                sink.add_uncond_branch(cur, cur + 4, *not_taken);
                put(sink, asm::branch::B { offset: 0 });
            }

            Inst::Args { .. } => {
                // Move the incoming float arguments from their AAPCS-VFP
                // registers into the staging registers the register allocator
                // expects them in (see `VfpArgs`).
                emit_vfp_unpack(sink, state.vfp_args);
            }
            Inst::Rets { .. } => {
                // Pseudo-instruction: no machine code.
            }
        }

        // `BrTable` and calls emit variable-length sequences, so they are
        // exempt from the per-instruction worst-case-size check.
        let variable_length = matches!(
            self,
            Inst::BrTable { .. }
                | Inst::Args { .. }
                | Inst::Call { .. }
                | Inst::CallInd { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::AtomicRmw64 { .. }
                | Inst::AtomicCas64 { .. }
                | Inst::AtomicStore64 { .. }
                | Inst::LoadExtName { .. }
        );
        let end = sink.cur_offset();
        debug_assert!(
            variable_length || (end - start) <= Inst::worst_case_size(),
            "instruction {self:?} exceeded worst-case size"
        );
    }

    fn pretty_print_inst(&self, state: &mut Self::State) -> String {
        self.print_with_state(state)
    }
}

/// Resolve an `AMode` for a VFP access, which only supports an immediate
/// offset. Returns the base GPR encoding and the byte offset.
fn resolve_fpu_amode(mem: &AMode, state: &EmitState) -> (Gpr, i32) {
    match mem.resolve(state) {
        ResolvedAMode::Imm { base, offset } => (machreg_to_gpr(base), offset),
        ResolvedAMode::Reg { .. } => {
            unimplemented!("arm32: register-offset VFP addressing is not supported")
        }
    }
}

/// Emit the LDAEX/op/STLEX retry loop for an atomic read-modify-write.
///
/// The load zero-extends a sub-word value into `rd`; the store truncates. For
/// add/sub/and/or/xor/nand/xchg the low byte/halfword of the arithmetic is
/// correct regardless of the operand's upper bits, so no extension is needed.
/// The min/max comparisons do extend both inputs to the access width.
fn emit_atomic_rmw(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    op: AtomicRmwOp,
    size: AtomicSize,
    rd: Gpr,
    addr: Gpr,
    operand: Gpr,
    tmp1: Gpr,
    tmp2: Gpr,
) {
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        asm::sync::LoadEx {
            acquire: true,
            size: size.to_asm(),
            rt: rd,
            rn: addr,
        },
    ); // ldaex{,b,h} rd, [addr]

    // Compute the new value into tmp1.
    let alu = |sink: &mut MachBuffers<Inst>, op: ALUOp| {
        put(
            sink,
            asm::dp::DpReg {
                op: op.to_asm(),
                s: false,
                rd: tmp1,
                rn: rd,
                rm: operand,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    match op {
        AtomicRmwOp::Add => alu(sink, ALUOp::Add),
        AtomicRmwOp::Sub => alu(sink, ALUOp::Sub),
        AtomicRmwOp::And => alu(sink, ALUOp::And),
        AtomicRmwOp::Or => alu(sink, ALUOp::Orr),
        AtomicRmwOp::Xor => alu(sink, ALUOp::Eor),
        AtomicRmwOp::Nand => {
            alu(sink, ALUOp::And);
            put(
                sink,
                asm::dp::DpReg {
                    op: asm::dp::DpOp::Mvn,
                    s: false,
                    rd: tmp1,
                    rn: Gpr(0),
                    rm: tmp1,
                    shift: asm::dp::Shift::NONE,
                },
            ); // mvn tmp1, tmp1
        }
        AtomicRmwOp::Xchg => {
            put(
                sink,
                asm::dp::DpReg {
                    op: asm::dp::DpOp::Mov,
                    s: false,
                    rd: tmp1,
                    rn: Gpr(0),
                    rm: operand,
                    shift: asm::dp::Shift::NONE,
                },
            ); // mov tmp1, operand
        }
        AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax => {
            let signed = matches!(op, AtomicRmwOp::Smin | AtomicRmwOp::Smax);
            let cond = match op {
                AtomicRmwOp::Umin => Cond::Lo,
                AtomicRmwOp::Umax => Cond::Hi,
                AtomicRmwOp::Smin => Cond::Lt,
                _ => Cond::Gt,
            };
            if size.is_subword() {
                // Extend both inputs to 32 bits so the comparison is correct,
                // using tmp1/tmp2 as scratch before selecting the result.
                let ext = size.extend_op(signed).to_asm();
                put(
                    sink,
                    asm::ext::Extend {
                        op: ext,
                        rd: tmp1,
                        rm: rd,
                    },
                ); // ext tmp1, rd
                put(
                    sink,
                    asm::ext::Extend {
                        op: ext,
                        rd: tmp2,
                        rm: operand,
                    },
                ); // ext tmp2, operand
                put(
                    sink,
                    asm::dp::DpReg {
                        op: CmpOp::Cmp.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: tmp1,
                        rm: tmp2,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: tmp1,
                        rn: Gpr(0),
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                ); // mov tmp1, operand
                put(
                    sink,
                    asm::dp::MovRegCond {
                        cond: cond.to_asm(),
                        rd: tmp1,
                        rm: rd,
                    },
                ); // tmp1 = rd if cond
            } else {
                // tmp1 = operand; cmp rd, operand; tmp1 = rd if `cond`.
                put(
                    sink,
                    asm::dp::DpReg {
                        op: asm::dp::DpOp::Mov,
                        s: false,
                        rd: tmp1,
                        rn: Gpr(0),
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    asm::dp::DpReg {
                        op: CmpOp::Cmp.to_asm(),
                        s: true,
                        rd: Gpr(0),
                        rn: rd,
                        rm: operand,
                        shift: asm::dp::Shift::NONE,
                    },
                );
                put(
                    sink,
                    asm::dp::MovRegCond {
                        cond: cond.to_asm(),
                        rd: tmp1,
                        rm: rd,
                    },
                );
            }
        }
    }

    put(
        sink,
        asm::sync::StoreEx {
            release: true,
            size: size.to_asm(),
            rd: tmp2,
            rt: tmp1,
            rn: addr,
        },
    ); // stlex{,b,h} tmp2, tmp1, [addr]
    put(
        sink,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: tmp2,
            imm: 0,
        },
    ); // cmp tmp2, #0
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, loop_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne loop
}

/// Emit the LDAEX/compare/STLEX retry loop for an atomic compare-and-swap.
fn emit_atomic_cas(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    size: AtomicSize,
    rd: Gpr,
    addr: Gpr,
    expected: Gpr,
    new: Gpr,
    tmp: Gpr,
) {
    let loop_lbl = sink.get_label();
    let done_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        asm::sync::LoadEx {
            acquire: true,
            size: size.to_asm(),
            rt: rd,
            rn: addr,
        },
    ); // ldaex{,b,h} rd, [addr]
    // `rd` is zero-extended; compare it against a zero-extended `expected` so
    // only the accessed byte/halfword participates.
    if size.is_subword() {
        let ext = size.extend_op(false).to_asm();
        put(
            sink,
            asm::ext::Extend {
                op: ext,
                rd: tmp,
                rm: expected,
            },
        ); // uxt tmp, expected
        put(
            sink,
            asm::dp::DpReg {
                op: CmpOp::Cmp.to_asm(),
                s: true,
                rd: Gpr(0),
                rn: rd,
                rm: tmp,
                shift: asm::dp::Shift::NONE,
            },
        ); // cmp rd, tmp
    } else {
        put(
            sink,
            asm::dp::DpReg {
                op: CmpOp::Cmp.to_asm(),
                s: true,
                rd: Gpr(0),
                rn: rd,
                rm: expected,
                shift: asm::dp::Shift::NONE,
            },
        ); // cmp rd, expected
    }
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, done_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne done
    put(
        sink,
        asm::sync::StoreEx {
            release: true,
            size: size.to_asm(),
            rd: tmp,
            rt: new,
            rn: addr,
        },
    ); // stlex{,b,h} tmp, new, [addr]
    put(
        sink,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: tmp,
            imm: 0,
        },
    ); // cmp tmp, #0
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, loop_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne loop
    sink.bind_label(done_lbl, state.ctrl_plane_mut());
}

/// Emit the LDAEXD/op/STLEXD retry loop for a 64-bit atomic read-modify-write.
/// The old value is loaded into (rd_lo, rd_hi) and the new value computed into
/// (nl, nh) before the paired store-exclusive.
fn emit_atomic_rmw64(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    op: AtomicRmwOp,
    rd_lo: Gpr,
    rd_hi: Gpr,
    addr: Gpr,
    op_lo: Gpr,
    op_hi: Gpr,
    nl: Gpr,
    nh: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(rd_hi.0, rd_lo.0 + 1, "ldaexd needs a consecutive pair");
    debug_assert_eq!(nh.0, nl.0 + 1, "stlexd needs a consecutive pair");
    const MOV: DpOp = DpOp::Mov;
    const MVN: DpOp = DpOp::Mvn;
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        asm::sync::LoadEx {
            acquire: true,
            size: asm::sync::Size::DWord,
            rt: rd_lo,
            rn: addr,
        },
    ); // ldaexd rd_lo,rd_hi,[addr]

    // Compute the new 64-bit value into (nl, nh).
    let dp = |sink: &mut MachBuffers<Inst>, op: DpOp, s: bool, rd: Gpr, rn: Gpr, rm: Gpr| {
        put(
            sink,
            asm::dp::DpReg {
                op,
                s,
                rd,
                rn,
                rm,
                shift: asm::dp::Shift::NONE,
            },
        );
    };
    match op {
        AtomicRmwOp::Add => {
            dp(sink, ALUOp::Add.to_asm(), true, nl, rd_lo, op_lo); // adds nl, rd_lo, op_lo
            dp(sink, ALUOp::Adc.to_asm(), false, nh, rd_hi, op_hi); // adc  nh, rd_hi, op_hi
        }
        AtomicRmwOp::Sub => {
            dp(sink, ALUOp::Sub.to_asm(), true, nl, rd_lo, op_lo); // subs nl, rd_lo, op_lo
            dp(sink, ALUOp::Sbc.to_asm(), false, nh, rd_hi, op_hi); // sbc  nh, rd_hi, op_hi
        }
        AtomicRmwOp::And | AtomicRmwOp::Nand => {
            dp(sink, ALUOp::And.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::And.to_asm(), false, nh, rd_hi, op_hi);
            if let AtomicRmwOp::Nand = op {
                dp(sink, MVN, false, nl, Gpr(0), nl); // mvn nl, nl
                dp(sink, MVN, false, nh, Gpr(0), nh); // mvn nh, nh
            }
        }
        AtomicRmwOp::Or => {
            dp(sink, ALUOp::Orr.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::Orr.to_asm(), false, nh, rd_hi, op_hi);
        }
        AtomicRmwOp::Xor => {
            dp(sink, ALUOp::Eor.to_asm(), false, nl, rd_lo, op_lo);
            dp(sink, ALUOp::Eor.to_asm(), false, nh, rd_hi, op_hi);
        }
        AtomicRmwOp::Xchg => {
            dp(sink, MOV, false, nl, Gpr(0), op_lo); // mov nl, op_lo
            dp(sink, MOV, false, nh, Gpr(0), op_hi); // mov nh, op_hi
        }
        AtomicRmwOp::Umin | AtomicRmwOp::Umax | AtomicRmwOp::Smin | AtomicRmwOp::Smax => {
            // Set flags for `old - operand` (64-bit) via subs/sbcs, using
            // (nl, nh) as scratch. The chosen condition is Z-independent (the
            // sbcs Z flag reflects only the high word), so equality never
            // affects the result — which is correct, since min/max of equal
            // values is that value either way.
            let cond = match op {
                AtomicRmwOp::Umin => Cond::Lo, // old <u operand
                AtomicRmwOp::Umax => Cond::Hs, // old >=u operand
                AtomicRmwOp::Smin => Cond::Lt, // old <s operand
                _ => Cond::Ge,                 // old >=s operand
            };
            dp(sink, ALUOp::Sub.to_asm(), true, nl, rd_lo, op_lo); // subs nl, rd_lo, op_lo
            dp(sink, ALUOp::Sbc.to_asm(), true, nh, rd_hi, op_hi); // sbcs nh, rd_hi, op_hi
            dp(sink, MOV, false, nl, Gpr(0), op_lo); // nl = operand (default)
            dp(sink, MOV, false, nh, Gpr(0), op_hi);
            put(
                sink,
                asm::dp::MovRegCond {
                    cond: cond.to_asm(),
                    rd: nl,
                    rm: rd_lo,
                },
            ); // nl = rd_lo if cond
            put(
                sink,
                asm::dp::MovRegCond {
                    cond: cond.to_asm(),
                    rd: nh,
                    rm: rd_hi,
                },
            ); // nh = rd_hi if cond
        }
    }

    put(
        sink,
        asm::sync::StoreEx {
            release: true,
            size: asm::sync::Size::DWord,
            rd: res,
            rt: nl,
            rn: addr,
        },
    ); // stlexd res, nl,nh,[addr]
    put(
        sink,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, loop_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne loop
}

/// Emit the LDAEXD/compare/STLEXD retry loop for a 64-bit compare-and-swap.
fn emit_atomic_cas64(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    rd_lo: Gpr,
    rd_hi: Gpr,
    addr: Gpr,
    exp_lo: Gpr,
    exp_hi: Gpr,
    new_lo: Gpr,
    new_hi: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(rd_hi.0, rd_lo.0 + 1, "ldaexd needs a consecutive pair");
    debug_assert_eq!(new_hi.0, new_lo.0 + 1, "stlexd needs a consecutive pair");
    let loop_lbl = sink.get_label();
    let done_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        asm::sync::LoadEx {
            acquire: true,
            size: asm::sync::Size::DWord,
            rt: rd_lo,
            rn: addr,
        },
    ); // ldaexd rd_lo,rd_hi,[addr]
    // Both halves must match `expected`.
    put(
        sink,
        asm::dp::DpReg {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: rd_lo,
            rm: exp_lo,
            shift: asm::dp::Shift::NONE,
        },
    ); // cmp rd_lo, exp_lo
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, done_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne done
    put(
        sink,
        asm::dp::DpReg {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: rd_hi,
            rm: exp_hi,
            shift: asm::dp::Shift::NONE,
        },
    ); // cmp rd_hi, exp_hi
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, done_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne done
    put(
        sink,
        asm::sync::StoreEx {
            release: true,
            size: asm::sync::Size::DWord,
            rd: res,
            rt: new_lo,
            rn: addr,
        },
    ); // stlexd res,new_lo,new_hi
    put(
        sink,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, loop_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne loop
    sink.bind_label(done_lbl, state.ctrl_plane_mut());
}

/// Emit the LDAEXD/STLEXD retry loop for a 64-bit atomic store. The load is
/// required to arm the exclusive monitor; its result is discarded.
fn emit_atomic_store64(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    addr: Gpr,
    src_lo: Gpr,
    src_hi: Gpr,
    scratch_lo: Gpr,
    scratch_hi: Gpr,
    res: Gpr,
) {
    debug_assert_eq!(
        scratch_hi.0,
        scratch_lo.0 + 1,
        "ldaexd needs a consecutive pair"
    );
    debug_assert_eq!(src_hi.0, src_lo.0 + 1, "stlexd needs a consecutive pair");
    let loop_lbl = sink.get_label();
    sink.bind_label(loop_lbl, state.ctrl_plane_mut());
    put(
        sink,
        asm::sync::LoadEx {
            acquire: true,
            size: asm::sync::Size::DWord,
            rt: scratch_lo,
            rn: addr,
        },
    ); // ldaexd scratch,[addr]
    put(
        sink,
        asm::sync::StoreEx {
            release: true,
            size: asm::sync::Size::DWord,
            rd: res,
            rt: src_lo,
            rn: addr,
        },
    ); // stlexd res, src,[addr]
    put(
        sink,
        asm::dp::DpImm {
            op: CmpOp::Cmp.to_asm(),
            s: true,
            rd: Gpr(0),
            rn: res,
            imm: 0,
        },
    ); // cmp res, #0
    let cur = sink.cur_offset();
    sink.use_label_at_offset(cur, loop_lbl, LabelUse::Branch26);
    put(
        sink,
        asm::branch::BCond {
            cond: Cond::Ne.to_asm(),
            offset: 0,
        },
    ); // bne loop
}

enum LoadStore {
    Load(LoadKind),
    Store(StoreKind),
}

fn emit_load_store(
    sink: &mut MachBuffers<Inst>,
    rt: Gpr,
    mem: &AMode,
    state: &EmitState,
    op: LoadStore,
) {
    use asm::mem::{HalfImm, HalfOp, LdrImm, LdrReg, StrImm, StrReg};
    match mem.resolve(state) {
        ResolvedAMode::Imm { base, offset } => {
            let rn = machreg_to_gpr(base);
            let half = |op| HalfImm { op, rt, rn, offset };
            match op {
                LoadStore::Load(LoadKind::Word) => put(
                    sink,
                    LdrImm {
                        byte: false,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Load(LoadKind::UByte) => put(
                    sink,
                    LdrImm {
                        byte: true,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Load(LoadKind::SByte) => put(sink, half(HalfOp::Ldrsb)),
                LoadStore::Load(LoadKind::UHalf) => put(sink, half(HalfOp::Ldrh)),
                LoadStore::Load(LoadKind::SHalf) => put(sink, half(HalfOp::Ldrsh)),
                LoadStore::Store(StoreKind::Word) => put(
                    sink,
                    StrImm {
                        byte: false,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Store(StoreKind::Byte) => put(
                    sink,
                    StrImm {
                        byte: true,
                        rt,
                        rn,
                        offset,
                    },
                ),
                LoadStore::Store(StoreKind::Half) => put(sink, half(HalfOp::Strh)),
            }
        }
        ResolvedAMode::Reg { base, index } => {
            let rn = machreg_to_gpr(base);
            let rm = machreg_to_gpr(index);
            match op {
                LoadStore::Load(LoadKind::Word) => put(
                    sink,
                    LdrReg {
                        byte: false,
                        rt,
                        rn,
                        rm,
                    },
                ),
                LoadStore::Load(LoadKind::UByte) => put(
                    sink,
                    LdrReg {
                        byte: true,
                        rt,
                        rn,
                        rm,
                    },
                ),
                LoadStore::Store(StoreKind::Word) => put(
                    sink,
                    StrReg {
                        byte: false,
                        rt,
                        rn,
                        rm,
                    },
                ),
                LoadStore::Store(StoreKind::Byte) => put(
                    sink,
                    StrReg {
                        byte: true,
                        rt,
                        rn,
                        rm,
                    },
                ),
                _ => unimplemented!("arm32: register-offset sub-word access not yet implemented"),
            }
        }
    }
}
