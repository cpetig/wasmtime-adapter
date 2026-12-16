//! Multiplies.

use crate::{COND_AL, Gpr, impl_encode};

/// `mul rd, rn, rm` -- MUL, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Mul {
    /// The destination register.
    pub rd: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl Mul {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | (self.rd.bits() << 16) | (self.rm.bits() << 8) | 0x90 | self.rn.bits()
    }
}
impl_encode!(Mul, a1);

/// `mla rd, rn, rm, ra` (`rd = rn * rm + ra`) -- MLA, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Mla {
    /// The destination register.
    pub rd: Gpr,
    /// The first factor.
    pub rn: Gpr,
    /// The second factor.
    pub rm: Gpr,
    /// The addend.
    pub ra: Gpr,
}

impl Mla {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | 0x0020_0000
            | (self.rd.bits() << 16)
            | (self.ra.bits() << 12)
            | (self.rm.bits() << 8)
            | 0x90
            | self.rn.bits()
    }
}
impl_encode!(Mla, a1);

/// `mls rd, rn, rm, ra` (`rd = ra - rn * rm`) -- MLS, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Mls {
    /// The destination register.
    pub rd: Gpr,
    /// The first factor.
    pub rn: Gpr,
    /// The second factor.
    pub rm: Gpr,
    /// The minuend.
    pub ra: Gpr,
}

impl Mls {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | 0x0060_0090
            | (self.rd.bits() << 16)
            | (self.ra.bits() << 12)
            | (self.rm.bits() << 8)
            | self.rn.bits()
    }
}
impl_encode!(Mls, a1);

/// `umull`/`smull rd_lo, rd_hi, rn, rm` -- UMULL/SMULL, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Mull {
    /// Signed (`smull`) rather than unsigned (`umull`).
    pub signed: bool,
    /// The low half of the result.
    pub rd_lo: Gpr,
    /// The high half of the result.
    pub rd_hi: Gpr,
    /// The first factor.
    pub rn: Gpr,
    /// The second factor.
    pub rm: Gpr,
}

impl Mull {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.signed {
            0x00c0_0000
        } else {
            0x0080_0000
        };
        COND_AL
            | base
            | (self.rd_hi.bits() << 16)
            | (self.rd_lo.bits() << 12)
            | (self.rm.bits() << 8)
            | 0x90
            | self.rn.bits()
    }
}
impl_encode!(Mull, a1);

/// `umlal`/`smlal rd_lo, rd_hi, rn, rm` -- UMLAL/SMLAL, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Mlal {
    /// Signed (`smlal`) rather than unsigned (`umlal`).
    pub signed: bool,
    /// The low half of the accumulator/result.
    pub rd_lo: Gpr,
    /// The high half of the accumulator/result.
    pub rd_hi: Gpr,
    /// The first factor.
    pub rn: Gpr,
    /// The second factor.
    pub rm: Gpr,
}

impl Mlal {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.signed {
            0x00e0_0000
        } else {
            0x00a0_0000
        };
        COND_AL
            | base
            | (self.rd_hi.bits() << 16)
            | (self.rd_lo.bits() << 12)
            | (self.rm.bits() << 8)
            | 0x90
            | self.rn.bits()
    }
}
impl_encode!(Mlal, a1);
