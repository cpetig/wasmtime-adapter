//! arm32 addressing modes and immediate/operand helpers.

use crate::isa::arm32::inst::*;
use crate::machinst::{OperandVisitor, Reg};
use cranelift_assembler_arm32 as asm;

pub use crate::isa::arm32::lower::isle::generated_code::{
    ALUOp, AMode, AtomicSize, BarrierOp, BfxOp, BitOp, CmpOp, Cond, DspMul3Op, DspMul4Op,
    DspMulLOp, ExtAddOp, ExtOp, FpuOp2, FpuOp3, FpuSize, LoadKind, ParAluOp, PkhOp, QAluOp, SatOp,
    ShiftOp, StoreKind,
};

impl AtomicSize {
    /// The instruction-mnemonic suffix for this access width (`ldrex`,
    /// `ldrexb`, `ldrexh`, `ldrexd`).
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            AtomicSize::Byte => "b",
            AtomicSize::Half => "h",
            AtomicSize::Word => "",
            AtomicSize::DWord => "d",
        }
    }

    /// True for a sub-word (byte or halfword) access.
    pub(crate) fn is_subword(self) -> bool {
        matches!(self, AtomicSize::Byte | AtomicSize::Half)
    }

    /// The sign/zero-extend op that widens a sub-word value of this size to a
    /// full 32-bit register.
    pub(crate) fn extend_op(self, signed: bool) -> ExtOp {
        match (self, signed) {
            (AtomicSize::Byte, false) => ExtOp::Uxtb,
            (AtomicSize::Byte, true) => ExtOp::Sxtb,
            (AtomicSize::Half, false) => ExtOp::Uxth,
            (AtomicSize::Half, true) => ExtOp::Sxth,
            _ => unreachable!("extend_op is only valid for sub-word sizes"),
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::sync::Size {
        match self {
            AtomicSize::Byte => asm::sync::Size::Byte,
            AtomicSize::Half => asm::sync::Size::Half,
            AtomicSize::Word => asm::sync::Size::Word,
            AtomicSize::DWord => asm::sync::Size::DWord,
        }
    }
}

/// A memory address resolved to a concrete base register and either an
/// immediate or register offset, ready for encoding.
pub(crate) enum ResolvedAMode {
    /// `[base, #offset]`
    Imm { base: Reg, offset: i32 },
    /// `[base, index]`
    Reg { base: Reg, index: Reg },
}

impl AMode {
    /// Collect the register operands referenced by this addressing mode.
    pub(crate) fn get_operands(&mut self, collector: &mut impl OperandVisitor) {
        // Only virtual registers are tracked; sp is implicit for the
        // stack-relative modes.
        fn use_if_virtual(collector: &mut impl OperandVisitor, reg: &mut Reg) {
            if reg.to_real_reg().is_none() {
                collector.reg_use(reg);
            }
        }
        match self {
            AMode::RegOffset { rn, .. } => use_if_virtual(collector, rn),
            AMode::RegReg { rn, rm } => {
                use_if_virtual(collector, rn);
                use_if_virtual(collector, rm);
            }
            AMode::SPOffset { .. } | AMode::SlotOffset { .. } | AMode::IncomingArg { .. } => {}
        }
    }

    /// Resolve this addressing mode against the current frame layout.
    pub(crate) fn resolve(&self, state: &EmitState) -> ResolvedAMode {
        match self {
            &AMode::RegOffset { rn, offset } => ResolvedAMode::Imm { base: rn, offset },
            &AMode::RegReg { rn, rm } => ResolvedAMode::Reg {
                base: rn,
                index: rm,
            },
            &AMode::SPOffset { offset } => ResolvedAMode::Imm {
                base: stack_reg(),
                offset: offset as i32,
            },
            &AMode::SlotOffset { offset } => {
                let fl = state.frame_layout();
                ResolvedAMode::Imm {
                    base: stack_reg(),
                    offset: (offset + i64::from(fl.outgoing_args_size)) as i32,
                }
            }
            &AMode::IncomingArg { offset } => {
                let fl = state.frame_layout();
                let sp_off = i64::from(fl.tail_args_size)
                    + i64::from(fl.setup_area_size)
                    + i64::from(fl.clobber_size)
                    + i64::from(fl.fixed_frame_storage_size)
                    + i64::from(fl.outgoing_args_size)
                    - offset;
                ResolvedAMode::Imm {
                    base: stack_reg(),
                    offset: sp_off as i32,
                }
            }
        }
    }

    /// Pretty-print this addressing mode.
    pub(crate) fn pretty_print(&self) -> String {
        match self {
            AMode::RegOffset { rn, offset } => {
                alloc::format!("[{}, #{}]", reg_name(*rn), offset)
            }
            AMode::RegReg { rn, rm } => {
                alloc::format!("[{}, {}]", reg_name(*rn), reg_name(*rm))
            }
            AMode::SPOffset { offset } => alloc::format!("[sp, #{offset}]"),
            AMode::SlotOffset { offset } => alloc::format!("[slot, #{offset}]"),
            AMode::IncomingArg { offset } => alloc::format!("[incoming_arg, #{offset}]"),
        }
    }
}

impl ALUOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ALUOp::And => "and",
            ALUOp::Eor => "eor",
            ALUOp::Sub => "sub",
            ALUOp::Rsb => "rsb",
            ALUOp::Add => "add",
            ALUOp::Adc => "adc",
            ALUOp::Sbc => "sbc",
            ALUOp::Orr => "orr",
            ALUOp::Bic => "bic",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dp::DpOp {
        match self {
            ALUOp::And => asm::dp::DpOp::And,
            ALUOp::Eor => asm::dp::DpOp::Eor,
            ALUOp::Sub => asm::dp::DpOp::Sub,
            ALUOp::Rsb => asm::dp::DpOp::Rsb,
            ALUOp::Add => asm::dp::DpOp::Add,
            ALUOp::Adc => asm::dp::DpOp::Adc,
            ALUOp::Sbc => asm::dp::DpOp::Sbc,
            ALUOp::Orr => asm::dp::DpOp::Orr,
            ALUOp::Bic => asm::dp::DpOp::Bic,
        }
    }
}

impl CmpOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            CmpOp::Tst => "tst",
            CmpOp::Teq => "teq",
            CmpOp::Cmp => "cmp",
            CmpOp::Cmn => "cmn",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dp::DpOp {
        match self {
            CmpOp::Tst => asm::dp::DpOp::Tst,
            CmpOp::Teq => asm::dp::DpOp::Teq,
            CmpOp::Cmp => asm::dp::DpOp::Cmp,
            CmpOp::Cmn => asm::dp::DpOp::Cmn,
        }
    }
}

impl BitOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            BitOp::Clz => "clz",
            BitOp::Rev => "rev",
            BitOp::Rev16 => "rev16",
            BitOp::Rbit => "rbit",
            BitOp::Revsh => "revsh",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::bits::BitOp {
        match self {
            BitOp::Clz => asm::bits::BitOp::Clz,
            BitOp::Rev => asm::bits::BitOp::Rev,
            BitOp::Rev16 => asm::bits::BitOp::Rev16,
            BitOp::Rbit => asm::bits::BitOp::Rbit,
            BitOp::Revsh => asm::bits::BitOp::Revsh,
        }
    }
}

impl QAluOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            QAluOp::Qadd => "qadd",
            QAluOp::Qsub => "qsub",
            QAluOp::Qdadd => "qdadd",
            QAluOp::Qdsub => "qdsub",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::sat::QOp {
        match self {
            QAluOp::Qadd => asm::sat::QOp::Qadd,
            QAluOp::Qsub => asm::sat::QOp::Qsub,
            QAluOp::Qdadd => asm::sat::QOp::Qdadd,
            QAluOp::Qdsub => asm::sat::QOp::Qdsub,
        }
    }
}

impl SatOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            SatOp::Ssat => "ssat",
            SatOp::Usat => "usat",
            SatOp::Ssat16 => "ssat16",
            SatOp::Usat16 => "usat16",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::sat::SatOp {
        match self {
            SatOp::Ssat => asm::sat::SatOp::Ssat,
            SatOp::Usat => asm::sat::SatOp::Usat,
            SatOp::Ssat16 => asm::sat::SatOp::Ssat16,
            SatOp::Usat16 => asm::sat::SatOp::Usat16,
        }
    }
}

impl BfxOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            BfxOp::Sbfx => "sbfx",
            BfxOp::Ubfx => "ubfx",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::bits::BfxOp {
        match self {
            BfxOp::Sbfx => asm::bits::BfxOp::Sbfx,
            BfxOp::Ubfx => asm::bits::BfxOp::Ubfx,
        }
    }
}

impl PkhOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            PkhOp::Pkhbt => "pkhbt",
            PkhOp::Pkhtb => "pkhtb",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::bits::PkhOp {
        match self {
            PkhOp::Pkhbt => asm::bits::PkhOp::Pkhbt,
            PkhOp::Pkhtb => asm::bits::PkhOp::Pkhtb,
        }
    }
}

impl ParAluOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ParAluOp::Sadd8 => "sadd8",
            ParAluOp::Sadd16 => "sadd16",
            ParAluOp::Ssub8 => "ssub8",
            ParAluOp::Ssub16 => "ssub16",
            ParAluOp::Sasx => "sasx",
            ParAluOp::Ssax => "ssax",
            ParAluOp::Qadd8 => "qadd8",
            ParAluOp::Qadd16 => "qadd16",
            ParAluOp::Qsub8 => "qsub8",
            ParAluOp::Qsub16 => "qsub16",
            ParAluOp::Qasx => "qasx",
            ParAluOp::Qsax => "qsax",
            ParAluOp::Shadd8 => "shadd8",
            ParAluOp::Shadd16 => "shadd16",
            ParAluOp::Shsub8 => "shsub8",
            ParAluOp::Shsub16 => "shsub16",
            ParAluOp::Shasx => "shasx",
            ParAluOp::Shsax => "shsax",
            ParAluOp::Uadd8 => "uadd8",
            ParAluOp::Uadd16 => "uadd16",
            ParAluOp::Usub8 => "usub8",
            ParAluOp::Usub16 => "usub16",
            ParAluOp::Uasx => "uasx",
            ParAluOp::Usax => "usax",
            ParAluOp::Uqadd8 => "uqadd8",
            ParAluOp::Uqadd16 => "uqadd16",
            ParAluOp::Uqsub8 => "uqsub8",
            ParAluOp::Uqsub16 => "uqsub16",
            ParAluOp::Uqasx => "uqasx",
            ParAluOp::Uqsax => "uqsax",
            ParAluOp::Uhadd8 => "uhadd8",
            ParAluOp::Uhadd16 => "uhadd16",
            ParAluOp::Uhsub8 => "uhsub8",
            ParAluOp::Uhsub16 => "uhsub16",
            ParAluOp::Uhasx => "uhasx",
            ParAluOp::Uhsax => "uhsax",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::parallel::ParOp {
        match self {
            ParAluOp::Sadd16 => asm::parallel::ParOp::Sadd16,
            ParAluOp::Sasx => asm::parallel::ParOp::Sasx,
            ParAluOp::Ssax => asm::parallel::ParOp::Ssax,
            ParAluOp::Ssub16 => asm::parallel::ParOp::Ssub16,
            ParAluOp::Sadd8 => asm::parallel::ParOp::Sadd8,
            ParAluOp::Ssub8 => asm::parallel::ParOp::Ssub8,
            ParAluOp::Qadd16 => asm::parallel::ParOp::Qadd16,
            ParAluOp::Qasx => asm::parallel::ParOp::Qasx,
            ParAluOp::Qsax => asm::parallel::ParOp::Qsax,
            ParAluOp::Qsub16 => asm::parallel::ParOp::Qsub16,
            ParAluOp::Qadd8 => asm::parallel::ParOp::Qadd8,
            ParAluOp::Qsub8 => asm::parallel::ParOp::Qsub8,
            ParAluOp::Shadd16 => asm::parallel::ParOp::Shadd16,
            ParAluOp::Shasx => asm::parallel::ParOp::Shasx,
            ParAluOp::Shsax => asm::parallel::ParOp::Shsax,
            ParAluOp::Shsub16 => asm::parallel::ParOp::Shsub16,
            ParAluOp::Shadd8 => asm::parallel::ParOp::Shadd8,
            ParAluOp::Shsub8 => asm::parallel::ParOp::Shsub8,
            ParAluOp::Uadd16 => asm::parallel::ParOp::Uadd16,
            ParAluOp::Uasx => asm::parallel::ParOp::Uasx,
            ParAluOp::Usax => asm::parallel::ParOp::Usax,
            ParAluOp::Usub16 => asm::parallel::ParOp::Usub16,
            ParAluOp::Uadd8 => asm::parallel::ParOp::Uadd8,
            ParAluOp::Usub8 => asm::parallel::ParOp::Usub8,
            ParAluOp::Uqadd16 => asm::parallel::ParOp::Uqadd16,
            ParAluOp::Uqasx => asm::parallel::ParOp::Uqasx,
            ParAluOp::Uqsax => asm::parallel::ParOp::Uqsax,
            ParAluOp::Uqsub16 => asm::parallel::ParOp::Uqsub16,
            ParAluOp::Uqadd8 => asm::parallel::ParOp::Uqadd8,
            ParAluOp::Uqsub8 => asm::parallel::ParOp::Uqsub8,
            ParAluOp::Uhadd16 => asm::parallel::ParOp::Uhadd16,
            ParAluOp::Uhasx => asm::parallel::ParOp::Uhasx,
            ParAluOp::Uhsax => asm::parallel::ParOp::Uhsax,
            ParAluOp::Uhsub16 => asm::parallel::ParOp::Uhsub16,
            ParAluOp::Uhadd8 => asm::parallel::ParOp::Uhadd8,
            ParAluOp::Uhsub8 => asm::parallel::ParOp::Uhsub8,
        }
    }
}

impl ExtOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ExtOp::Sxtb => "sxtb",
            ExtOp::Sxth => "sxth",
            ExtOp::Uxtb => "uxtb",
            ExtOp::Uxth => "uxth",
            ExtOp::Sxtb16 => "sxtb16",
            ExtOp::Uxtb16 => "uxtb16",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::ext::ExtOp {
        match self {
            ExtOp::Sxtb => asm::ext::ExtOp::Sxtb,
            ExtOp::Sxth => asm::ext::ExtOp::Sxth,
            ExtOp::Uxtb => asm::ext::ExtOp::Uxtb,
            ExtOp::Uxth => asm::ext::ExtOp::Uxth,
            ExtOp::Sxtb16 => asm::ext::ExtOp::Sxtb16,
            ExtOp::Uxtb16 => asm::ext::ExtOp::Uxtb16,
        }
    }
}

impl ExtAddOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ExtAddOp::Sxtab => "sxtab",
            ExtAddOp::Sxtah => "sxtah",
            ExtAddOp::Sxtab16 => "sxtab16",
            ExtAddOp::Uxtab => "uxtab",
            ExtAddOp::Uxtah => "uxtah",
            ExtAddOp::Uxtab16 => "uxtab16",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::ext::ExtAddOp {
        match self {
            ExtAddOp::Sxtab => asm::ext::ExtAddOp::Sxtab,
            ExtAddOp::Sxtah => asm::ext::ExtAddOp::Sxtah,
            ExtAddOp::Sxtab16 => asm::ext::ExtAddOp::Sxtab16,
            ExtAddOp::Uxtab => asm::ext::ExtAddOp::Uxtab,
            ExtAddOp::Uxtah => asm::ext::ExtAddOp::Uxtah,
            ExtAddOp::Uxtab16 => asm::ext::ExtAddOp::Uxtab16,
        }
    }
}

impl DspMul3Op {
    pub(crate) fn name(self) -> &'static str {
        match self {
            DspMul3Op::Smulbb => "smulbb",
            DspMul3Op::Smulbt => "smulbt",
            DspMul3Op::Smultb => "smultb",
            DspMul3Op::Smultt => "smultt",
            DspMul3Op::Smulwb => "smulwb",
            DspMul3Op::Smulwt => "smulwt",
            DspMul3Op::Smmul => "smmul",
            DspMul3Op::Smuad => "smuad",
            DspMul3Op::Smusd => "smusd",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dsp::Dsp3Op {
        match self {
            DspMul3Op::Smulbb => asm::dsp::Dsp3Op::Smulbb,
            DspMul3Op::Smulbt => asm::dsp::Dsp3Op::Smulbt,
            DspMul3Op::Smultb => asm::dsp::Dsp3Op::Smultb,
            DspMul3Op::Smultt => asm::dsp::Dsp3Op::Smultt,
            DspMul3Op::Smulwb => asm::dsp::Dsp3Op::Smulwb,
            DspMul3Op::Smulwt => asm::dsp::Dsp3Op::Smulwt,
            DspMul3Op::Smmul => asm::dsp::Dsp3Op::Smmul,
            DspMul3Op::Smuad => asm::dsp::Dsp3Op::Smuad,
            DspMul3Op::Smusd => asm::dsp::Dsp3Op::Smusd,
        }
    }
}

impl DspMul4Op {
    pub(crate) fn name(self) -> &'static str {
        match self {
            DspMul4Op::Smlabb => "smlabb",
            DspMul4Op::Smlabt => "smlabt",
            DspMul4Op::Smlatb => "smlatb",
            DspMul4Op::Smlatt => "smlatt",
            DspMul4Op::Smlawb => "smlawb",
            DspMul4Op::Smlawt => "smlawt",
            DspMul4Op::Smmla => "smmla",
            DspMul4Op::Smmls => "smmls",
            DspMul4Op::Smlad => "smlad",
            DspMul4Op::Smlsd => "smlsd",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dsp::Dsp4Op {
        match self {
            DspMul4Op::Smlabb => asm::dsp::Dsp4Op::Smlabb,
            DspMul4Op::Smlabt => asm::dsp::Dsp4Op::Smlabt,
            DspMul4Op::Smlatb => asm::dsp::Dsp4Op::Smlatb,
            DspMul4Op::Smlatt => asm::dsp::Dsp4Op::Smlatt,
            DspMul4Op::Smlawb => asm::dsp::Dsp4Op::Smlawb,
            DspMul4Op::Smlawt => asm::dsp::Dsp4Op::Smlawt,
            DspMul4Op::Smmla => asm::dsp::Dsp4Op::Smmla,
            DspMul4Op::Smmls => asm::dsp::Dsp4Op::Smmls,
            DspMul4Op::Smlad => asm::dsp::Dsp4Op::Smlad,
            DspMul4Op::Smlsd => asm::dsp::Dsp4Op::Smlsd,
        }
    }
}

impl DspMulLOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            DspMulLOp::Smlalbb => "smlalbb",
            DspMulLOp::Smlalbt => "smlalbt",
            DspMulLOp::Smlaltb => "smlaltb",
            DspMulLOp::Smlaltt => "smlaltt",
            DspMulLOp::Smlald => "smlald",
            DspMulLOp::Smlsld => "smlsld",
            DspMulLOp::Umaal => "umaal",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dsp::DspLongOp {
        match self {
            DspMulLOp::Smlalbb => asm::dsp::DspLongOp::Smlalbb,
            DspMulLOp::Smlalbt => asm::dsp::DspLongOp::Smlalbt,
            DspMulLOp::Smlaltb => asm::dsp::DspLongOp::Smlaltb,
            DspMulLOp::Smlaltt => asm::dsp::DspLongOp::Smlaltt,
            DspMulLOp::Smlald => asm::dsp::DspLongOp::Smlald,
            DspMulLOp::Smlsld => asm::dsp::DspLongOp::Smlsld,
            DspMulLOp::Umaal => asm::dsp::DspLongOp::Umaal,
        }
    }
}

impl BarrierOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            BarrierOp::Dmb => "dmb sy",
            BarrierOp::Dsb => "dsb sy",
            BarrierOp::Isb => "isb sy",
            BarrierOp::Clrex => "clrex",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::sync::BarrierOp {
        match self {
            BarrierOp::Dmb => asm::sync::BarrierOp::Dmb,
            BarrierOp::Dsb => asm::sync::BarrierOp::Dsb,
            BarrierOp::Isb => asm::sync::BarrierOp::Isb,
            BarrierOp::Clrex => asm::sync::BarrierOp::Clrex,
        }
    }
}

impl ShiftOp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            ShiftOp::Lsl => "lsl",
            ShiftOp::Lsr => "lsr",
            ShiftOp::Asr => "asr",
            ShiftOp::Ror => "ror",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::dp::ShiftKind {
        match self {
            ShiftOp::Lsl => asm::dp::ShiftKind::Lsl,
            ShiftOp::Lsr => asm::dp::ShiftKind::Lsr,
            ShiftOp::Asr => asm::dp::ShiftKind::Asr,
            ShiftOp::Ror => asm::dp::ShiftKind::Ror,
        }
    }
}

impl Cond {
    /// The condition that is true exactly when `self` is false.
    pub(crate) fn invert(self) -> Cond {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Hs => Cond::Lo,
            Cond::Lo => Cond::Hs,
            Cond::Mi => Cond::Pl,
            Cond::Pl => Cond::Mi,
            Cond::Vs => Cond::Vc,
            Cond::Vc => Cond::Vs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Cond::Eq => "eq",
            Cond::Ne => "ne",
            Cond::Hs => "hs",
            Cond::Lo => "lo",
            Cond::Mi => "mi",
            Cond::Pl => "pl",
            Cond::Vs => "vs",
            Cond::Vc => "vc",
            Cond::Hi => "hi",
            Cond::Ls => "ls",
            Cond::Ge => "ge",
            Cond::Lt => "lt",
            Cond::Gt => "gt",
            Cond::Le => "le",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::Cond {
        match self {
            Cond::Eq => asm::Cond::Eq,
            Cond::Ne => asm::Cond::Ne,
            Cond::Hs => asm::Cond::Hs,
            Cond::Lo => asm::Cond::Lo,
            Cond::Mi => asm::Cond::Mi,
            Cond::Pl => asm::Cond::Pl,
            Cond::Vs => asm::Cond::Vs,
            Cond::Vc => asm::Cond::Vc,
            Cond::Hi => asm::Cond::Hi,
            Cond::Ls => asm::Cond::Ls,
            Cond::Ge => asm::Cond::Ge,
            Cond::Lt => asm::Cond::Lt,
            Cond::Gt => asm::Cond::Gt,
            Cond::Le => asm::Cond::Le,
        }
    }
}

impl LoadKind {
    pub(crate) fn mnemonic(self) -> &'static str {
        match self {
            LoadKind::Word => "ldr",
            LoadKind::UByte => "ldrb",
            LoadKind::SByte => "ldrsb",
            LoadKind::UHalf => "ldrh",
            LoadKind::SHalf => "ldrsh",
        }
    }
}

impl StoreKind {
    pub(crate) fn mnemonic(self) -> &'static str {
        match self {
            StoreKind::Word => "str",
            StoreKind::Byte => "strb",
            StoreKind::Half => "strh",
        }
    }
}

impl FpuSize {
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            FpuSize::F32 => "f32",
            FpuSize::F64 => "f64",
        }
    }
}

impl FpuOp3 {
    pub(crate) fn name(self) -> &'static str {
        match self {
            FpuOp3::Vadd => "vadd",
            FpuOp3::Vsub => "vsub",
            FpuOp3::Vmul => "vmul",
            FpuOp3::Vdiv => "vdiv",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::vfp::Vfp3Op {
        match self {
            FpuOp3::Vadd => asm::vfp::Vfp3Op::Vadd,
            FpuOp3::Vsub => asm::vfp::Vfp3Op::Vsub,
            FpuOp3::Vmul => asm::vfp::Vfp3Op::Vmul,
            FpuOp3::Vdiv => asm::vfp::Vfp3Op::Vdiv,
        }
    }
}

impl FpuOp2 {
    pub(crate) fn name(self) -> &'static str {
        match self {
            FpuOp2::Vmov => "vmov",
            FpuOp2::Vneg => "vneg",
            FpuOp2::Vabs => "vabs",
            FpuOp2::Vsqrt => "vsqrt",
        }
    }

    /// The equivalent operand type of the `cranelift-assembler-arm32` crate.
    pub(crate) fn to_asm(self) -> asm::vfp::Vfp2Op {
        match self {
            FpuOp2::Vmov => asm::vfp::Vfp2Op::Vmov,
            FpuOp2::Vneg => asm::vfp::Vfp2Op::Vneg,
            FpuOp2::Vabs => asm::vfp::Vfp2Op::Vabs,
            FpuOp2::Vsqrt => asm::vfp::Vfp2Op::Vsqrt,
        }
    }
}

/// Decode a 12-bit rotated data-processing immediate back to its value, for
/// pretty-printing.
pub fn decode_rotated_imm(enc: u32) -> u32 {
    asm::decode_modified_imm(enc)
}

/// Encode `val` as an A32 data-processing immediate: an 8-bit value rotated
/// right by an even amount. Returns the 12-bit encoded operand (`rot << 8 |
/// imm8`) if representable.
pub fn encode_rotated_imm(val: u32) -> Option<u32> {
    asm::encode_modified_imm(val)
}

/// How the floating-point arguments of a call are passed in VFP registers
/// under the AAPCS-VFP (hard-float) procedure call standard.
///
/// AAPCS-VFP passes up to sixteen `f32`s in `s0`-`s15` and `f64`s in the
/// aliasing `d0`-`d7`, back-filling a single-precision register left free
/// when a double was aligned (`f(f32, f64, f32)` uses `s0`, `d1`, `s1`).
/// The register allocator cannot model registers that alias each other, so
/// float arguments are allocated to *staging* registers instead: the `k`th
/// register-passed float argument lives in `d<k>` (an `f32` in its low half,
/// `s<2k>`). Calls move the staging registers into the AAPCS-VFP positions
/// right before the branch, and function entry moves them back.
///
/// The position of the `k`th argument is never above `s<2k>`, so moving
/// arguments in increasing order (and back in decreasing order) never
/// overwrites a staging register that is still to be read, and needs no
/// scratch register.
///
/// This value records only what is needed to recompute the moves: the number
/// of register-passed float arguments and which of them are `f64`s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VfpArgs {
    count: u8,
    f64_mask: u16,
}

/// One float argument's move between its staging register and its AAPCS-VFP
/// register; see [`VfpArgs`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfpArgMove {
    /// The staging register `d<staging>`.
    pub staging: u8,
    /// The first single-precision register of the AAPCS-VFP position; for
    /// an `f64` this is even and the register is `d<target_s / 2>`.
    pub target_s: u8,
    /// Whether the argument is an `f64`.
    pub is_f64: bool,
}

impl VfpArgMove {
    /// Whether the argument has to move at all.
    pub fn is_nop(&self) -> bool {
        self.target_s == 2 * self.staging
    }
}

/// Assigns AAPCS-VFP argument registers, in argument order.
#[derive(Default)]
pub(crate) struct AapcsVfpAllocator {
    /// Bit `n` is set when `s<n>` is taken.
    used: u16,
    /// Set once an argument did not fit: AAPCS-VFP then passes all further
    /// float arguments on the stack (no back-filling after that).
    exhausted: bool,
    args: VfpArgs,
}

impl AapcsVfpAllocator {
    /// Allocates the next float argument. Returns its staging register
    /// `d<k>`, or `None` if it is passed on the stack.
    pub(crate) fn alloc(&mut self, is_f64: bool) -> Option<u8> {
        if self.exhausted {
            return None;
        }
        match first_free(self.used, is_f64) {
            Some(s) => {
                self.used |= if is_f64 { 0b11 << s } else { 1 << s };
                let k = self.args.count;
                if is_f64 {
                    self.args.f64_mask |= 1 << k;
                }
                self.args.count += 1;
                Some(k)
            }
            None => {
                self.exhausted = true;
                None
            }
        }
    }

    pub(crate) fn finish(self) -> VfpArgs {
        self.args
    }
}

/// The lowest free `s` register (an even one starting a free pair for an
/// `f64`) among `s0`-`s15`.
fn first_free(used: u16, is_f64: bool) -> Option<u8> {
    if is_f64 {
        (0..16u8).step_by(2).find(|s| used & (0b11 << s) == 0)
    } else {
        (0..16u8).find(|s| used & (1 << s) == 0)
    }
}

impl VfpArgs {
    /// The float arguments of a signature with these parameters.
    pub fn from_params(params: &[crate::ir::AbiParam]) -> Self {
        let mut alloc = AapcsVfpAllocator::default();
        for param in params {
            match param.value_type {
                crate::ir::types::F32 => {
                    alloc.alloc(false);
                }
                crate::ir::types::F64 => {
                    alloc.alloc(true);
                }
                _ => {}
            }
        }
        alloc.finish()
    }

    /// The moves for all register-passed float arguments, in argument order.
    pub fn moves(self) -> smallvec::SmallVec<[VfpArgMove; 16]> {
        let mut used = 0u16;
        (0..self.count)
            .map(|k| {
                let is_f64 = self.f64_mask & (1 << k) != 0;
                let target_s = first_free(used, is_f64).unwrap();
                used |= if is_f64 {
                    0b11 << target_s
                } else {
                    1 << target_s
                };
                VfpArgMove {
                    staging: k,
                    target_s,
                    is_f64,
                }
            })
            .collect()
    }

    /// Whether no argument has to move.
    pub fn is_identity(self) -> bool {
        self.moves().iter().all(|m| m.is_nop())
    }
}

#[cfg(test)]
mod vfp_args_tests {
    use super::*;
    use crate::ir::AbiParam;
    use crate::ir::types::{F32, F64, I32};

    fn targets(tys: &[crate::ir::Type]) -> alloc::vec::Vec<(u8, u8, bool)> {
        let params: alloc::vec::Vec<_> = tys.iter().map(|t| AbiParam::new(*t)).collect();
        VfpArgs::from_params(&params)
            .moves()
            .iter()
            .map(|m| (m.staging, m.target_s, m.is_f64))
            .collect()
    }

    #[test]
    fn aapcs_vfp_positions() {
        // fmaf(a, b, c): s0, s1, s2.
        assert_eq!(
            targets(&[F32, F32, F32]),
            [(0, 0, false), (1, 1, false), (2, 2, false)]
        );
        // f32, f64, f32: s0, d1, then s1 is back-filled.
        assert_eq!(
            targets(&[F32, F64, F32]),
            [(0, 0, false), (1, 2, true), (2, 1, false)]
        );
        // Integer arguments do not take VFP registers.
        assert_eq!(
            targets(&[I32, F64, I32, F32]),
            [(0, 0, true), (1, 2, false)]
        );
        // Seventeen f32s: s0-s15, the last goes on the stack.
        assert_eq!(targets(&[F32; 17]).len(), 16);
        // Nine f64s: d0-d7; the ninth and every float after it go on the
        // stack, without back-filling.
        let mut tys = alloc::vec![F64; 9];
        tys.push(F32);
        assert_eq!(targets(&tys).len(), 8);
    }

    #[test]
    fn moves_never_clobber_pending_staging_registers() {
        // Every argument's position is at or below its staging register.
        let tys = [F32, F64, F32, F64, F32, F32, F64, F32, F32, F32];
        for m in targets(&tys) {
            assert!(m.1 <= 2 * m.0);
        }
    }
}
