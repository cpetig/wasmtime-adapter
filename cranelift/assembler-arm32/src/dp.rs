//! Data-processing instructions (ARM ARM A8.8, "Data-processing").

use crate::{COND_AL, Gpr, impl_encode};

/// The 4-bit data-processing opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum DpOp {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Tst,
    Teq,
    Cmp,
    Cmn,
    Orr,
    Mov,
    Bic,
    Mvn,
}

impl DpOp {
    /// The opcode field (bits 24:21).
    pub fn opcode(self) -> u32 {
        match self {
            DpOp::And => 0b0000,
            DpOp::Eor => 0b0001,
            DpOp::Sub => 0b0010,
            DpOp::Rsb => 0b0011,
            DpOp::Add => 0b0100,
            DpOp::Adc => 0b0101,
            DpOp::Sbc => 0b0110,
            DpOp::Rsc => 0b0111,
            DpOp::Tst => 0b1000,
            DpOp::Teq => 0b1001,
            DpOp::Cmp => 0b1010,
            DpOp::Cmn => 0b1011,
            DpOp::Orr => 0b1100,
            DpOp::Mov => 0b1101,
            DpOp::Bic => 0b1110,
            DpOp::Mvn => 0b1111,
        }
    }
}

/// The type of an immediate or register shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm shift mnemonics")]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftKind {
    /// The 2-bit `type` field (bits 6:5).
    pub fn bits(self) -> u32 {
        match self {
            ShiftKind::Lsl => 0b00,
            ShiftKind::Lsr => 0b01,
            ShiftKind::Asr => 0b10,
            ShiftKind::Ror => 0b11,
        }
    }
}

/// A constant shift applied to a register operand (`imm5` and `type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shift {
    /// The shift type.
    pub kind: ShiftKind,
    /// The 5-bit shift amount field (an amount of 0 with `Lsr`/`Asr` means 32;
    /// with `Ror` it means `rrx`).
    pub amount: u8,
}

impl Shift {
    /// No shift (`lsl #0`).
    pub const NONE: Shift = Shift {
        kind: ShiftKind::Lsl,
        amount: 0,
    };
    /// Rotate right with extend (`ror #0`).
    pub const RRX: Shift = Shift {
        kind: ShiftKind::Ror,
        amount: 0,
    };
}

/// `<op>{s} rd, rn, #imm` -- data processing (immediate), ARM ARM A8.8 encoding
/// A1 of ADD/SUB/AND/.../MOV/MVN/CMP (immediate).
///
/// `imm12` is the already-encoded modified immediate (see
/// [`encode_modified_imm`](crate::encode_modified_imm)). Unused register
/// operands (`rn` of `mov`/`mvn`, `rd` of `cmp`/`tst`/...) must be `r0`.
#[derive(Clone, Copy, Debug)]
pub struct DpImm {
    /// The operation.
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The encoded modified immediate (12 bits).
    pub imm12: u32,
}

impl DpImm {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | (1 << 25)
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | (self.imm12 & 0xfff)
    }
}
impl_encode!(DpImm, a1);

/// `<op>{s} rd, rn, rm{, <shift> #imm}` -- data processing (register), ARM ARM
/// encoding A1 of ADD/SUB/AND/.../MOV/MVN/CMP (register) and the immediate-shift
/// forms `lsl`/`lsr`/`asr`/`ror`/`rrx` (which are `mov` with a shift).
#[derive(Clone, Copy, Debug)]
pub struct DpReg {
    /// The operation.
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The (shifted) second operand register.
    pub rm: Gpr,
    /// The constant shift applied to `rm`.
    pub shift: Shift,
}

impl DpReg {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | ((u32::from(self.shift.amount) & 0x1f) << 7)
            | (self.shift.kind.bits() << 5)
            | self.rm.bits()
    }
}
impl_encode!(DpReg, a1);

/// `<op>{s} rd, rn, rm, <shift> rs` -- data processing (register-shifted
/// register), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct DpRegShiftedReg {
    /// The operation.
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The shifted register.
    pub rm: Gpr,
    /// The shift type.
    pub kind: ShiftKind,
    /// The register holding the shift amount.
    pub rs: Gpr,
}

impl DpRegShiftedReg {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | (self.rs.bits() << 8)
            | (self.kind.bits() << 5)
            | (1 << 4)
            | self.rm.bits()
    }
}
impl_encode!(DpRegShiftedReg, a1);

/// `mov<cond> rd, rm` -- a conditional register move (MOV (register), A1).
#[derive(Clone, Copy, Debug)]
pub struct MovRegCond {
    /// The condition under which the move happens.
    pub cond: crate::Cond,
    /// The destination register.
    pub rd: Gpr,
    /// The source register.
    pub rm: Gpr,
}

impl MovRegCond {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        self.cond.a32() | 0x01a0_0000 | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(MovRegCond, a1);

/// `nop` (NOP, ARM ARM encoding A1, ARMv6K and later).
#[derive(Clone, Copy, Debug)]
pub struct Nop;

impl Nop {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0320_f000
    }
}
impl_encode!(Nop, a1);

/// `udf #imm16` -- permanently undefined (UDF, ARM ARM encoding A1).
#[derive(Clone, Copy, Debug)]
pub struct Udf {
    /// The 16-bit immediate.
    pub imm16: u16,
}

impl Udf {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let imm = u32::from(self.imm16);
        0xe7f0_00f0 | ((imm >> 4) << 8) | (imm & 0xf)
    }
}
impl_encode!(Udf, a1);
