//! Bit-field and bit-manipulation instructions.

use crate::{COND_AL, Gpr, impl_encode};

/// Single-source bit-manipulation operations (`op rd, rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum BitOp {
    Clz,
    Rev,
    Rev16,
    Rbit,
    Revsh,
}

impl BitOp {
    /// The instruction word for `op rd, rm` with `rd`/`rm` zeroed.
    fn template(self) -> u32 {
        match self {
            BitOp::Clz => 0x016f_0f10,
            BitOp::Rev => 0x06bf_0f30,
            BitOp::Rev16 => 0x06bf_0fb0,
            BitOp::Rbit => 0x06ff_0f30,
            BitOp::Revsh => 0x06ff_0fb0,
        }
    }
}

/// `clz`/`rev`/`rev16`/`rbit`/`revsh rd, rm` -- CLZ, REV, REV16, RBIT, REVSH,
/// ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct BitUnary {
    /// The operation.
    pub op: BitOp,
    /// The destination register.
    pub rd: Gpr,
    /// The source register.
    pub rm: Gpr,
}

impl BitUnary {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | self.op.template() | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(BitUnary, a1);

/// `bfc rd, #lsb, #width` -- BFC, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Bfc {
    /// The destination register.
    pub rd: Gpr,
    /// The least significant bit of the field.
    pub lsb: u8,
    /// The width of the field (at least 1).
    pub width: u8,
}

impl Bfc {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (lsb, width) = (u32::from(self.lsb), u32::from(self.width));
        let msb = lsb + width - 1;
        COND_AL | 0x07c0_001f | (msb << 16) | (self.rd.bits() << 12) | (lsb << 7)
    }
}
impl_encode!(Bfc, a1);

/// `bfi rd, rn, #lsb, #width` -- BFI, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Bfi {
    /// The destination register.
    pub rd: Gpr,
    /// The source register.
    pub rn: Gpr,
    /// The least significant bit of the field.
    pub lsb: u8,
    /// The width of the field (at least 1).
    pub width: u8,
}

impl Bfi {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (lsb, width) = (u32::from(self.lsb), u32::from(self.width));
        let msb = lsb + width - 1;
        COND_AL | 0x07c0_0010 | (msb << 16) | (self.rd.bits() << 12) | (lsb << 7) | self.rn.bits()
    }
}
impl_encode!(Bfi, a1);

/// Bit-field extract flavours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum BfxOp {
    Sbfx,
    Ubfx,
}

/// `sbfx`/`ubfx rd, rn, #lsb, #width` -- SBFX/UBFX, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Bfx {
    /// The operation.
    pub op: BfxOp,
    /// The destination register.
    pub rd: Gpr,
    /// The source register.
    pub rn: Gpr,
    /// The least significant bit of the field.
    pub lsb: u8,
    /// The width of the field (at least 1).
    pub width: u8,
}

impl Bfx {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let template = match self.op {
            BfxOp::Sbfx => 0x07a0_0050,
            BfxOp::Ubfx => 0x07e0_0050,
        };
        COND_AL
            | template
            | ((u32::from(self.width) - 1) << 16)
            | (self.rd.bits() << 12)
            | (u32::from(self.lsb) << 7)
            | self.rn.bits()
    }
}
impl_encode!(Bfx, a1);

/// The pack-halfword flavours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum PkhOp {
    Pkhbt,
    Pkhtb,
}

/// `pkhbt`/`pkhtb rd, rn, rm` (no shift) -- PKH, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Pkh {
    /// The operation.
    pub op: PkhOp,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand.
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl Pkh {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let template = match self.op {
            PkhOp::Pkhbt => 0x0680_0010,
            PkhOp::Pkhtb => 0x0680_0050,
        };
        COND_AL | template | (self.rn.bits() << 16) | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(Pkh, a1);

/// `sel rd, rn, rm` -- SEL, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Sel {
    /// The destination register.
    pub rd: Gpr,
    /// The first operand (selected where GE is set).
    pub rn: Gpr,
    /// The second operand.
    pub rm: Gpr,
}

impl Sel {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0680_0fb0 | (self.rn.bits() << 16) | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl_encode!(Sel, a1);
