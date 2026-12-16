//! Loads and stores.

use crate::{COND_AL, Gpr, impl_encode};

fn sign_and_magnitude(offset: i32) -> (u32, u32) {
    if offset < 0 {
        (0, offset.unsigned_abs())
    } else {
        (1, offset as u32)
    }
}

/// `ldr{b} rt, [rn, #+/-imm12]` -- LDR/LDRB (immediate, offset), ARM ARM
/// encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct LdrImm {
    /// Load a byte (`ldrb`) instead of a word.
    pub byte: bool,
    /// The destination register.
    pub rt: Gpr,
    /// The base register.
    pub rn: Gpr,
    /// The signed byte offset (magnitude below 4096).
    pub offset: i32,
}

impl LdrImm {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        ldr_str_imm(true, self.byte, self.rt, self.rn, self.offset)
    }
}
impl_encode!(LdrImm, a1);

/// `str{b} rt, [rn, #+/-imm12]` -- STR/STRB (immediate, offset), ARM ARM
/// encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct StrImm {
    /// Store a byte (`strb`) instead of a word.
    pub byte: bool,
    /// The source register.
    pub rt: Gpr,
    /// The base register.
    pub rn: Gpr,
    /// The signed byte offset (magnitude below 4096).
    pub offset: i32,
}

impl StrImm {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        ldr_str_imm(false, self.byte, self.rt, self.rn, self.offset)
    }
}
impl_encode!(StrImm, a1);

fn ldr_str_imm(load: bool, byte: bool, rt: Gpr, rn: Gpr, offset: i32) -> u32 {
    let (u_bit, mag) = sign_and_magnitude(offset);
    assert!(mag < 4096, "arm32 ldr/str offset out of range: {offset}");
    COND_AL
        | 0x0400_0000
        | (1 << 24) // P = 1 (offset addressing)
        | (u_bit << 23)
        | (u32::from(byte) << 22)
        | (u32::from(load) << 20)
        | (rn.bits() << 16)
        | (rt.bits() << 12)
        | mag
}

/// `ldr{b} rt, [rn, rm]` -- LDR/LDRB (register), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct LdrReg {
    /// Load a byte (`ldrb`) instead of a word.
    pub byte: bool,
    /// The destination register.
    pub rt: Gpr,
    /// The base register.
    pub rn: Gpr,
    /// The (added) index register.
    pub rm: Gpr,
}

impl LdrReg {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        ldr_str_reg(true, self.byte, self.rt, self.rn, self.rm)
    }
}
impl_encode!(LdrReg, a1);

/// `str{b} rt, [rn, rm]` -- STR/STRB (register), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct StrReg {
    /// Store a byte (`strb`) instead of a word.
    pub byte: bool,
    /// The source register.
    pub rt: Gpr,
    /// The base register.
    pub rn: Gpr,
    /// The (added) index register.
    pub rm: Gpr,
}

impl StrReg {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        ldr_str_reg(false, self.byte, self.rt, self.rn, self.rm)
    }
}
impl_encode!(StrReg, a1);

fn ldr_str_reg(load: bool, byte: bool, rt: Gpr, rn: Gpr, rm: Gpr) -> u32 {
    COND_AL
        | 0x0600_0000
        | (1 << 24) // P = 1
        | (1 << 23) // U = 1 (add)
        | (u32::from(byte) << 22)
        | (u32::from(load) << 20)
        | (rn.bits() << 16)
        | (rt.bits() << 12)
        | rm.bits()
}

/// The halfword / signed-byte load/store flavours of the "extra load/store"
/// instruction class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum HalfOp {
    Strh,
    Ldrh,
    Ldrsb,
    Ldrsh,
}

/// `ldrh`/`strh`/`ldrsb`/`ldrsh rt, [rn, #+/-imm8]` -- LDRH/STRH/LDRSB/LDRSH
/// (immediate), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct HalfImm {
    /// The operation.
    pub op: HalfOp,
    /// The transfer register.
    pub rt: Gpr,
    /// The base register.
    pub rn: Gpr,
    /// The signed byte offset (magnitude below 256).
    pub offset: i32,
}

impl HalfImm {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (load, s, h) = match self.op {
            HalfOp::Strh => (false, 0, 1),
            HalfOp::Ldrh => (true, 0, 1),
            HalfOp::Ldrsb => (true, 1, 0),
            HalfOp::Ldrsh => (true, 1, 1),
        };
        let (u_bit, mag) = sign_and_magnitude(self.offset);
        assert!(
            mag < 256,
            "arm32 ldrh/strh offset out of range: {}",
            self.offset
        );
        let imm_h = (mag >> 4) & 0xf;
        let imm_l = mag & 0xf;
        COND_AL
            | (1 << 24) // P = 1
            | (u_bit << 23)
            | (1 << 22) // immediate form
            | (u32::from(load) << 20)
            | (self.rn.bits() << 16)
            | (self.rt.bits() << 12)
            | (imm_h << 8)
            | (1 << 7)
            | (s << 6)
            | (h << 5)
            | (1 << 4)
            | imm_l
    }
}
impl_encode!(HalfImm, a1);

/// `ldmia`/`stmia rn{!}, {reglist}` -- LDM/STM (increment after), ARM ARM
/// encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct LdmStm {
    /// Load (`ldm`) rather than store (`stm`).
    pub load: bool,
    /// The base register.
    pub rn: Gpr,
    /// Write the final address back to `rn`.
    pub writeback: bool,
    /// Bit `i` set means register `ri` is transferred.
    pub reg_list: u16,
}

impl LdmStm {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let base = if self.load { 0x0890_0000 } else { 0x0880_0000 };
        let wb = if self.writeback { 0x0020_0000 } else { 0 };
        COND_AL | base | wb | (self.rn.bits() << 16) | u32::from(self.reg_list)
    }
}
impl_encode!(LdmStm, a1);

/// `push {reglist}` (`stmdb sp!`) -- PUSH, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Push {
    /// Bit `i` set means register `ri` is pushed.
    pub reg_list: u16,
}

impl Push {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x092d_0000 | u32::from(self.reg_list)
    }
}
impl_encode!(Push, a1);

/// `pop {reglist}` (`ldmia sp!`) -- POP, ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct Pop {
    /// Bit `i` set means register `ri` is popped.
    pub reg_list: u16,
}

impl Pop {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x08bd_0000 | u32::from(self.reg_list)
    }
}
impl_encode!(Pop, a1);
