//! Integer division (ARMv7VE / ARMv8, or optional in ARMv7-R/-A).

use crate::{COND_AL, Gpr, impl_encode};

/// `sdiv`/`udiv rd, rn, rm` -- SDIV/UDIV, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Div {
    /// Signed (`sdiv`) rather than unsigned (`udiv`).
    pub signed: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The dividend.
    pub rn: Gpr,
    /// The divisor.
    pub rm: Gpr,
}

impl Div {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.signed {
            0x0710_f010
        } else {
            0x0730_f010
        };
        COND_AL | base | (self.rd.bits() << 16) | (self.rm.bits() << 8) | self.rn.bits()
    }
}
impl_encode!(Div, a1);
