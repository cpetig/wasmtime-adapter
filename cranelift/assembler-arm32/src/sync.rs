//! Synchronization primitives and barriers.

use crate::{COND_AL, Gpr, impl_encode};

/// The width of an exclusive or acquire/release access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "self-explanatory sizes")]
pub enum Size {
    Byte,
    Half,
    Word,
    DWord,
}

impl Size {
    /// The size field (bits 22:21) of an exclusive/acquire-release encoding.
    fn bits(self) -> u32 {
        let sz = match self {
            Size::Word => 0b00,
            Size::DWord => 0b01,
            Size::Byte => 0b10,
            Size::Half => 0b11,
        };
        sz << 21
    }
}

/// `ldrex{b,h,d}` / `ldaex{b,h,d} rt, [rn]` -- LDREX, LDREXB, LDREXH, LDREXD,
/// LDAEX, LDAEXB, LDAEXH, LDAEXD, ARM ARM encoding A1 (acquire forms: ARMv8).
#[derive(Clone, Copy, Debug)]
pub struct LoadEx {
    /// Use the load-acquire exclusive (`ldaex`) form.
    pub acquire: bool,
    /// The access size.
    pub size: Size,
    /// The destination register.
    pub rt: Gpr,
    /// The address register.
    pub rn: Gpr,
}

impl LoadEx {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.acquire {
            0x0190_0e9f
        } else {
            0x0190_0f9f
        };
        COND_AL | base | self.size.bits() | (self.rn.bits() << 16) | (self.rt.bits() << 12)
    }
}
impl_encode!(LoadEx, a1);

/// `strex{b,h,d}` / `stlex{b,h,d} rd, rt, [rn]` -- STREX, STREXB, STREXH,
/// STREXD, STLEX, STLEXB, STLEXH, STLEXD, ARM ARM encoding A1 (release forms:
/// ARMv8).
#[derive(Clone, Copy, Debug)]
pub struct StoreEx {
    /// Use the store-release exclusive (`stlex`) form.
    pub release: bool,
    /// The access size.
    pub size: Size,
    /// The status result register.
    pub rd: Gpr,
    /// The value register.
    pub rt: Gpr,
    /// The address register.
    pub rn: Gpr,
}

impl StoreEx {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.release {
            0x0180_0e90
        } else {
            0x0180_0f90
        };
        COND_AL
            | base
            | self.size.bits()
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | self.rt.bits()
    }
}
impl_encode!(StoreEx, a1);

/// `lda{b,h} rt, [rn]` -- LDA, LDAB, LDAH (ARMv8), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Lda {
    /// The access size (byte, half or word).
    pub size: Size,
    /// The destination register.
    pub rt: Gpr,
    /// The address register.
    pub rn: Gpr,
}

impl Lda {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0190_0c9f | self.size.bits() | (self.rn.bits() << 16) | (self.rt.bits() << 12)
    }
}
impl_encode!(Lda, a1);

/// `stl{b,h} rt, [rn]` -- STL, STLB, STLH (ARMv8), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Stl {
    /// The access size (byte, half or word).
    pub size: Size,
    /// The source register.
    pub rt: Gpr,
    /// The address register.
    pub rn: Gpr,
}

impl Stl {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0180_fc90 | self.size.bits() | (self.rn.bits() << 16) | self.rt.bits()
    }
}
impl_encode!(Stl, a1);

/// Barrier and monitor-clearing operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum BarrierOp {
    Dmb,
    Dsb,
    Isb,
    Clrex,
}

/// `dmb sy` / `dsb sy` / `isb sy` / `clrex` -- DMB, DSB, ISB, CLREX, ARM ARM
/// encoding A1 (full-system option).
#[derive(Clone, Copy, Debug)]
pub struct Barrier {
    /// The operation.
    pub op: BarrierOp,
}

impl Barrier {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        match self.op {
            BarrierOp::Dmb => 0xf57f_f05f,
            BarrierOp::Dsb => 0xf57f_f04f,
            BarrierOp::Isb => 0xf57f_f06f,
            BarrierOp::Clrex => 0xf57f_f01f,
        }
    }
}
impl_encode!(Barrier, a1);
