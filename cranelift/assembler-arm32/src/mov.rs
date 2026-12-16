//! 16-bit immediate moves.

use crate::{COND_AL, Gpr, impl_encode};

/// `movw rd, #imm16` -- MOV (immediate), ARM ARM encoding A2 (ARMv6T2+).
#[derive(Clone, Copy, Debug)]
pub struct Movw {
    /// The destination register.
    pub rd: Gpr,
    /// The 16-bit immediate (zero-extended into `rd`).
    pub imm16: u32,
}

impl Movw {
    /// ARM ARM encoding A2.
    fn a2(&self) -> u32 {
        let imm4 = (self.imm16 >> 12) & 0xf;
        let imm12 = self.imm16 & 0xfff;
        COND_AL | 0x0300_0000 | (imm4 << 16) | (self.rd.bits() << 12) | imm12
    }
}
impl_encode!(Movw, a2);

/// `movt rd, #imm16` -- MOVT, ARM ARM encoding A1 (ARMv6T2+).
#[derive(Clone, Copy, Debug)]
pub struct Movt {
    /// The destination register.
    pub rd: Gpr,
    /// The 16-bit immediate placed in the top half of `rd`.
    pub imm16: u32,
}

impl Movt {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let imm4 = (self.imm16 >> 12) & 0xf;
        let imm12 = self.imm16 & 0xfff;
        COND_AL | 0x0340_0000 | (imm4 << 16) | (self.rd.bits() << 12) | imm12
    }
}
impl_encode!(Movt, a1);
