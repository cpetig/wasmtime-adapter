//! Branches.

use crate::{COND_AL, Cond, Gpr, impl_encode};

/// `b <label>` -- B, ARM ARM encoding A1. `imm24` is the word offset field
/// (usually zero, patched later through a relocation).
#[derive(Clone, Copy, Debug)]
pub struct B {
    /// The 24-bit branch offset field.
    pub imm24: u32,
}

impl B {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0a00_0000 | (self.imm24 & 0x00ff_ffff)
    }
}
impl_encode!(B, a1);

/// `b<cond> <label>` -- B (conditional), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct BCond {
    /// The condition.
    pub cond: Cond,
    /// The 24-bit branch offset field.
    pub imm24: u32,
}

impl BCond {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        self.cond.a32() | 0x0a00_0000 | (self.imm24 & 0x00ff_ffff)
    }
}
impl_encode!(BCond, a1);

/// `bl <label>` -- BL (immediate), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Bl {
    /// The 24-bit branch offset field.
    pub imm24: u32,
}

impl Bl {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0b00_0000 | (self.imm24 & 0x00ff_ffff)
    }
}
impl_encode!(Bl, a1);

/// `bx rm` -- BX, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Bx {
    /// The target register.
    pub rm: Gpr,
}

impl Bx {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x012f_ff10 | self.rm.bits()
    }
}
impl_encode!(Bx, a1);

/// `blx rm` -- BLX (register), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Blx {
    /// The target register.
    pub rm: Gpr,
}

impl Blx {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x012f_ff30 | self.rm.bits()
    }
}
impl_encode!(Blx, a1);
