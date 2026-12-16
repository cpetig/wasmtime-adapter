//! Saturating arithmetic.

use crate::{COND_AL, Gpr, impl_encode};

/// Saturating add/subtract flavours (`op rd, rm, rn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum QOp {
    Qadd,
    Qsub,
    Qdadd,
    Qdsub,
}

/// `qadd`/`qsub`/`qdadd`/`qdsub rd, rm, rn` -- QADD, QSUB, QDADD, QDSUB, ARM
/// ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Qarith {
    /// The operation.
    pub op: QOp,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand (`rm` in the manual's syntax).
    pub rm: Gpr,
    /// The second operand.
    pub rn: Gpr,
}

impl Qarith {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let template = match self.op {
            QOp::Qadd => 0x0100_0050,
            QOp::Qsub => 0x0120_0050,
            QOp::Qdadd => 0x0140_0050,
            QOp::Qdsub => 0x0160_0050,
        };
        COND_AL | template | (self.rn.bits() << 16) | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(Qarith, a1);

/// Saturate flavours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum SatOp {
    Ssat,
    Usat,
    Ssat16,
    Usat16,
}

/// `ssat`/`usat`/`ssat16`/`usat16 rd, #sat_bits, rm` (no shift) -- SSAT, USAT,
/// SSAT16, USAT16, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Sat {
    /// The operation.
    pub op: SatOp,
    /// The destination register.
    pub rd: Gpr,
    /// The saturation bit position as written in assembly syntax.
    pub sat_bits: u8,
    /// The source register.
    pub rm: Gpr,
}

impl Sat {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (template, signed) = match self.op {
            SatOp::Ssat => (0x06a0_0010, true),
            SatOp::Usat => (0x06e0_0010, false),
            SatOp::Ssat16 => (0x06a0_0f30, true),
            SatOp::Usat16 => (0x06e0_0f30, false),
        };
        // Signed operations encode `sat_bits - 1`; unsigned encode `sat_bits`.
        let sat = u32::from(self.sat_bits);
        let field = if signed { sat - 1 } else { sat };
        COND_AL | template | (field << 16) | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(Sat, a1);
