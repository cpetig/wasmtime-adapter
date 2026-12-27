//! Advanced SIMD (NEON) instructions.
//!
//! These work on single `d` registers, except those with operands of twice the
//! width, which need a `q` register, that is an even `d` register and the next
//! one. The instructions that calculate with floats treat denormals as zero on
//! 32-bit Arm, so there are none of them here.

use crate::{COND_AL, DReg, Gpr, Thumb, impl_encode};

/// The size of a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "the number of bits")]
pub enum NeonSize {
    S8,
    S16,
    S32,
    S64,
}

impl NeonSize {
    /// The `size` field.
    fn field(self) -> u32 {
        match self {
            NeonSize::S8 => 0,
            NeonSize::S16 => 1,
            NeonSize::S32 => 2,
            NeonSize::S64 => 3,
        }
    }

    /// The width in bits.
    pub fn bits(self) -> u32 {
        8 << self.field()
    }
}

/// The T32 encoding of an Advanced SIMD data-processing instruction: the A32 word
/// `1111 001U ...` becomes `111U 1111 ...`.
fn t32_data(a32: u32) -> Thumb {
    Thumb::Wide(0xef00_0000 | ((a32 & 0x0100_0000) << 4) | (a32 & 0x00ff_ffff))
}

/// The T32 encoding of an Advanced SIMD load or store: `1111 0100 ...` becomes
/// `1111 1001 ...`.
fn t32_memory(a32: u32) -> Thumb {
    Thumb::Wide(0xf900_0000 | (a32 & 0x00ff_ffff))
}

/// The `Vd`, `Vn` and `Vm` fields.
fn vd(r: DReg) -> u32 {
    let (v, d) = r.split();
    (v << 12) | (d << 22)
}
fn vn(r: DReg) -> u32 {
    let (v, n) = r.split();
    (v << 16) | (n << 7)
}
fn vm(r: DReg) -> u32 {
    let (v, m) = r.split();
    v | (m << 5)
}

fn check_q(r: DReg) {
    debug_assert!(
        r.0 % 2 == 0,
        "a `q` register starts at an even `d` register"
    );
}

/// Operations on the lanes of two registers. `S` and `U` are the signed and the
/// unsigned variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Neon3Op {
    Vadd,
    Vsub,
    Vmul,
    Vand,
    Vbic,
    Vorr,
    Vorn,
    Veor,
    VqaddS,
    VqaddU,
    VqsubS,
    VqsubU,
    VrhaddU,
    Vceq,
    VcgeS,
    VcgeU,
    VcgtS,
    VcgtU,
    VmaxS,
    VmaxU,
    VminS,
    VminU,
    Vpadd,
    VpmaxU,
    VqrdmulhS,
}

/// `v<op>.<size> dd, dn, dm` -- three registers of the same length, encodings A1 and
/// T1 with `Q` = 0.
///
/// Computes `d = n <op> m` for each lane. The compares set all bits of a lane if they
/// are true. Bitwise operations ignore the size. `vpadd` and `vpmax` combine adjacent
/// lanes, first of `n`, then of `m`.
#[derive(Clone, Copy, Debug)]
pub struct Neon3 {
    /// The operation.
    pub op: Neon3Op,
    /// The size of the lanes.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The first operand.
    pub n: DReg,
    /// The second operand.
    pub m: DReg,
}

impl Neon3 {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let (base, max) = match self.op {
            Neon3Op::Vadd => (0xf200_0800, NeonSize::S64),
            Neon3Op::Vsub => (0xf300_0800, NeonSize::S64),
            Neon3Op::Vmul => (0xf200_0910, NeonSize::S32),
            Neon3Op::VqaddS => (0xf200_0010, NeonSize::S64),
            Neon3Op::VqaddU => (0xf300_0010, NeonSize::S64),
            Neon3Op::VqsubS => (0xf200_0210, NeonSize::S64),
            Neon3Op::VqsubU => (0xf300_0210, NeonSize::S64),
            Neon3Op::VrhaddU => (0xf300_0100, NeonSize::S32),
            Neon3Op::Vceq => (0xf300_0810, NeonSize::S32),
            Neon3Op::VcgeS => (0xf200_0310, NeonSize::S32),
            Neon3Op::VcgeU => (0xf300_0310, NeonSize::S32),
            Neon3Op::VcgtS => (0xf200_0300, NeonSize::S32),
            Neon3Op::VcgtU => (0xf300_0300, NeonSize::S32),
            Neon3Op::VmaxS => (0xf200_0600, NeonSize::S32),
            Neon3Op::VmaxU => (0xf300_0600, NeonSize::S32),
            Neon3Op::VminS => (0xf200_0610, NeonSize::S32),
            Neon3Op::VminU => (0xf300_0610, NeonSize::S32),
            Neon3Op::Vpadd => (0xf200_0b10, NeonSize::S32),
            Neon3Op::VpmaxU => (0xf300_0a00, NeonSize::S32),
            Neon3Op::VqrdmulhS => (0xf300_0b00, NeonSize::S32),
            // The size field is a part of the operation.
            Neon3Op::Vand => return self.registers(0xf200_0110),
            Neon3Op::Vbic => return self.registers(0xf210_0110),
            Neon3Op::Vorr => return self.registers(0xf220_0110),
            Neon3Op::Vorn => return self.registers(0xf230_0110),
            Neon3Op::Veor => return self.registers(0xf300_0110),
        };
        debug_assert!(
            self.size.bits() <= max.bits(),
            "{:?} has no lanes of {:?}",
            self.op,
            self.size
        );
        self.registers(base | (self.size.field() << 20))
    }

    fn registers(&self, base: u32) -> u32 {
        base | vd(self.d) | vn(self.n) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(Neon3, a1, t1);

/// `vbsl dd, dn, dm` -- VBSL, encodings A1 and T1 with `Q` = 0.
///
/// Selects the bits of `n` where `d` is set, and those of `m` elsewhere.
#[derive(Clone, Copy, Debug)]
pub struct NeonVbsl {
    /// The mask and the destination register.
    pub d: DReg,
    /// The bits for ones in the mask.
    pub n: DReg,
    /// The bits for zeros in the mask.
    pub m: DReg,
}

impl NeonVbsl {
    /// encoding A1.
    fn a1(&self) -> u32 {
        0xf310_0110 | vd(self.d) | vn(self.n) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVbsl, a1, t1);

/// `vshl.<s|u><size> dd, dm, dn` -- VSHL (register), encodings A1 and T1 with `Q` = 0.
///
/// Shifts each lane of `m` left by the signed low byte of the same lane of `n`, so
/// negative amounts shift right.
#[derive(Clone, Copy, Debug)]
pub struct NeonVshl {
    /// Whether right shifts are logical ones.
    pub unsigned: bool,
    /// The size of the lanes.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The value.
    pub m: DReg,
    /// The amounts.
    pub n: DReg,
}

impl NeonVshl {
    /// encoding A1.
    fn a1(&self) -> u32 {
        0xf200_0400
            | (u32::from(self.unsigned) << 24)
            | (self.size.field() << 20)
            | vd(self.d)
            | vn(self.n)
            | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVshl, a1, t1);

/// Operations on the lanes of one register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Neon2Op {
    /// Reverse the lanes in each doubleword.
    Vrev64,
    /// Add adjacent lanes to lanes of twice the size, signed.
    VpaddlS,
    /// Add adjacent lanes to lanes of twice the size, unsigned.
    VpaddlU,
    Vcls,
    Vclz,
    Vcnt,
    Vmvn,
    Vabs,
    Vneg,
    /// Clear the sign bit of floats.
    VabsF,
    /// Flip the sign bit of floats.
    VnegF,
    /// Convert signed integers to floats, rounding to the nearest one.
    VcvtFromS,
    /// Convert unsigned integers to floats, rounding to the nearest one.
    VcvtFromU,
    /// Convert floats to signed integers, saturating and rounding towards zero.
    VcvtToS,
    /// Convert floats to unsigned integers, saturating and rounding towards zero.
    VcvtToU,
}

/// `v<op>.<size> dd, dm` -- two registers, encodings A1 and T1 with `Q` = 0.
///
/// Computes `d = <op>(m)` for each lane.
#[derive(Clone, Copy, Debug)]
pub struct Neon2 {
    /// The operation.
    pub op: Neon2Op,
    /// The size of the lanes.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The source register.
    pub m: DReg,
}

impl Neon2 {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let base = match self.op {
            Neon2Op::Vrev64 => 0xf3b0_0000,
            Neon2Op::VpaddlS => 0xf3b0_0200,
            Neon2Op::VpaddlU => 0xf3b0_0280,
            Neon2Op::Vcls => 0xf3b0_0400,
            Neon2Op::Vclz => 0xf3b0_0480,
            Neon2Op::Vcnt => 0xf3b0_0500,
            Neon2Op::Vmvn => 0xf3b0_0580,
            Neon2Op::Vabs => 0xf3b1_0300,
            Neon2Op::Vneg => 0xf3b1_0380,
            Neon2Op::VabsF => 0xf3b1_0700,
            Neon2Op::VnegF => 0xf3b1_0780,
            Neon2Op::VcvtFromS => 0xf3b3_0600,
            Neon2Op::VcvtFromU => 0xf3b3_0680,
            Neon2Op::VcvtToS => 0xf3b3_0700,
            Neon2Op::VcvtToU => 0xf3b3_0780,
        };
        debug_assert!(
            match self.op {
                Neon2Op::Vcnt | Neon2Op::Vmvn => self.size == NeonSize::S8,
                Neon2Op::VabsF
                | Neon2Op::VnegF
                | Neon2Op::VcvtFromS
                | Neon2Op::VcvtFromU
                | Neon2Op::VcvtToS
                | Neon2Op::VcvtToU => self.size == NeonSize::S32,
                _ => self.size != NeonSize::S64,
            },
            "{:?} has no lanes of {:?}",
            self.op,
            self.size
        );
        base | (self.size.field() << 18) | vd(self.d) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(Neon2, a1, t1);

/// Permutations of the lanes of two registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeonPermuteOp {
    /// Exchange the odd lanes of the first register with the even ones of the second.
    Vtrn,
    /// Collect the even lanes of both registers in the first, the odd ones in the second.
    Vuzp,
    /// Interleave the lanes of the registers, the opposite of `Vuzp`.
    Vzip,
}

/// `v<op>.<size> dd, dm` -- VTRN, VUZP and VZIP, encodings A1 and T1 with `Q` = 0.
///
/// Changes both registers.
#[derive(Clone, Copy, Debug)]
pub struct NeonPermute {
    /// The operation.
    pub op: NeonPermuteOp,
    /// The size of the lanes: with 32 bits, all operations would do the same, and there
    /// is only `Vtrn`.
    pub size: NeonSize,
    /// The first register.
    pub d: DReg,
    /// The second register.
    pub m: DReg,
}

impl NeonPermute {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let (base, max) = match self.op {
            NeonPermuteOp::Vtrn => (0xf3b2_0080, 32),
            NeonPermuteOp::Vuzp => (0xf3b2_0100, 16),
            NeonPermuteOp::Vzip => (0xf3b2_0180, 16),
        };
        debug_assert!(self.size.bits() <= max);
        base | (self.size.field() << 18) | vd(self.d) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonPermute, a1, t1);

/// `vext.8 dd, dn, dm, #amount` -- VEXT, encodings A1 and T1 with `Q` = 0.
///
/// Eight consecutive bytes of `n` and `m`, starting with byte `amount` of `n`.
#[derive(Clone, Copy, Debug)]
pub struct NeonVext {
    /// The destination register.
    pub d: DReg,
    /// The low bytes.
    pub n: DReg,
    /// The high bytes.
    pub m: DReg,
    /// The first byte, less than 8.
    pub amount: u8,
}

impl NeonVext {
    /// encoding A1.
    fn a1(&self) -> u32 {
        debug_assert!(self.amount < 8);
        0xf2b0_0000 | (u32::from(self.amount) << 8) | vd(self.d) | vn(self.n) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVext, a1, t1);

/// Shifts by an immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeonShiftOp {
    /// Left, by 0 to `size - 1`.
    Vshl,
    /// Right, filling with the sign, by 1 to `size`.
    VshrS,
    /// Right, filling with zeros, by 1 to `size`.
    VshrU,
}

/// `vshl`/`vshr.<size> dd, dm, #amount` -- VSHL (immediate), VSHR, encodings A1 and T1
/// with `Q` = 0.
#[derive(Clone, Copy, Debug)]
pub struct NeonShiftImm {
    /// The operation.
    pub op: NeonShiftOp,
    /// The size of the lanes.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The source register.
    pub m: DReg,
    /// The amount.
    pub amount: u8,
}

impl NeonShiftImm {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let bits = self.size.bits();
        let amount = u32::from(self.amount);
        // `L:imm6` is the size plus or minus the amount.
        let (base, imm7) = match self.op {
            NeonShiftOp::Vshl => {
                debug_assert!(amount < bits);
                (0xf280_0510, bits + amount)
            }
            NeonShiftOp::VshrS | NeonShiftOp::VshrU => {
                debug_assert!((1..=bits).contains(&amount));
                let unsigned = self.op == NeonShiftOp::VshrU;
                (0xf280_0010 | (u32::from(unsigned) << 24), 2 * bits - amount)
            }
        };
        base | ((imm7 & 0x3f) << 16) | ((imm7 >> 6) << 7) | vd(self.d) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonShiftImm, a1, t1);

/// `vmovl.<s|u><size> qd, dm` -- VMOVL, encodings A1 and T1.
///
/// Extends each lane of `m` to twice its size.
#[derive(Clone, Copy, Debug)]
pub struct NeonVmovl {
    /// Whether to extend with zeros instead of the sign.
    pub unsigned: bool,
    /// The size of the source lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The first of the two destination registers.
    pub qd: DReg,
    /// The source register.
    pub m: DReg,
}

impl NeonVmovl {
    /// encoding A1.
    fn a1(&self) -> u32 {
        check_q(self.qd);
        debug_assert!(self.size != NeonSize::S64);
        0xf280_0a10
            | (u32::from(self.unsigned) << 24)
            | (self.size.bits() << 16)
            | vd(self.qd)
            | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVmovl, a1, t1);

/// `vmull.<s|u><size> qd, dn, dm` -- VMULL (integer), encodings A1 and T1.
///
/// Multiplies the lanes of `n` and `m` to products of twice their size.
#[derive(Clone, Copy, Debug)]
pub struct NeonVmull {
    /// Whether the lanes are unsigned.
    pub unsigned: bool,
    /// The size of the source lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The first of the two destination registers.
    pub qd: DReg,
    /// The first operand.
    pub n: DReg,
    /// The second operand.
    pub m: DReg,
}

impl NeonVmull {
    /// encoding A1.
    fn a1(&self) -> u32 {
        check_q(self.qd);
        debug_assert!(self.size != NeonSize::S64);
        0xf280_0c00
            | (u32::from(self.unsigned) << 24)
            | (self.size.field() << 20)
            | vd(self.qd)
            | vn(self.n)
            | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVmull, a1, t1);

/// Operations that make lanes half as wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeonNarrowOp {
    /// Take the low half.
    Vmovn,
    /// Saturate signed lanes to unsigned ones.
    Vqmovun,
    /// Saturate signed lanes to signed ones.
    VqmovnS,
    /// Saturate unsigned lanes to unsigned ones.
    VqmovnU,
}

/// `vmovn`/`vqmovn`/`vqmovun.<size> dd, qm` -- VMOVN, VQMOVN, VQMOVUN, encodings A1
/// and T1.
#[derive(Clone, Copy, Debug)]
pub struct NeonNarrow {
    /// The operation.
    pub op: NeonNarrowOp,
    /// The size of the resulting lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The first of the two source registers.
    pub qm: DReg,
}

impl NeonNarrow {
    /// encoding A1.
    fn a1(&self) -> u32 {
        check_q(self.qm);
        debug_assert!(self.size != NeonSize::S64);
        let base = match self.op {
            NeonNarrowOp::Vmovn => 0xf3b2_0200,
            NeonNarrowOp::Vqmovun => 0xf3b2_0240,
            NeonNarrowOp::VqmovnS => 0xf3b2_0280,
            NeonNarrowOp::VqmovnU => 0xf3b2_02c0,
        };
        base | (self.size.field() << 18) | vd(self.d) | vm(self.qm)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonNarrow, a1, t1);

/// `vtbl.8 dd, {dn, ...}, dm` -- VTBL, encodings A1 and T1.
///
/// Byte `i` of the result is byte `m[i]` of the table of one to four consecutive
/// registers, or zero if that is outside of it.
#[derive(Clone, Copy, Debug)]
pub struct NeonVtbl {
    /// The destination register.
    pub d: DReg,
    /// The first register of the table.
    pub n: DReg,
    /// The number of registers in the table.
    pub len: u8,
    /// The indices.
    pub m: DReg,
}

impl NeonVtbl {
    /// encoding A1.
    fn a1(&self) -> u32 {
        debug_assert!((1..=4).contains(&self.len) && self.n.0 + self.len <= 32);
        0xf3b0_0800 | (u32::from(self.len - 1) << 8) | vd(self.d) | vn(self.n) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVtbl, a1, t1);

/// The `x` bits of the encodings that name a lane of a register.
fn lane_bits(size: NeonSize, lane: u8, what: &str) -> u32 {
    debug_assert!(size != NeonSize::S64);
    debug_assert!(u32::from(lane) < 64 / size.bits(), "no such lane in {what}");
    u32::from(lane)
}

/// `vdup.<size> dd, dm[lane]` -- VDUP (scalar), encodings A1 and T1 with `Q` = 0.
///
/// Copies one lane of `m` to all lanes of `d`.
#[derive(Clone, Copy, Debug)]
pub struct NeonVdupLane {
    /// The size of the lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The source register.
    pub m: DReg,
    /// The index of the lane.
    pub lane: u8,
}

impl NeonVdupLane {
    /// encoding A1.
    fn a1(&self) -> u32 {
        // The lowest set bit gives the size, the bits above it the lane.
        let imm4 = (2 * lane_bits(self.size, self.lane, "vdup") + 1) << self.size.field();
        0xf3b0_0c00 | (imm4 << 16) | vd(self.d) | vm(self.m)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVdupLane, a1, t1);

/// `vdup.<size> dd, rt` -- VDUP (Arm core register), encodings A1 and T1 with `Q` = 0.
///
/// Copies the low bits of `rt` to all lanes of `d`.
#[derive(Clone, Copy, Debug)]
pub struct NeonVdup {
    /// The size of the lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The destination register.
    pub d: DReg,
    /// The source register.
    pub rt: Gpr,
}

impl NeonVdup {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let size = match self.size {
            NeonSize::S8 => 1 << 22,
            NeonSize::S16 => 1 << 5,
            NeonSize::S32 => 0,
            NeonSize::S64 => unreachable!("no 64-bit core registers"),
        };
        COND_AL | 0x0e80_0b10 | size | vn(self.d) | (self.rt.bits() << 12)
    }

    /// T32 encoding: the A32 word with the condition field `1110`.
    fn t_same(&self) -> Thumb {
        Thumb::Wide(self.a1())
    }
}
impl_encode!(NeonVdup, a1, t_same);

/// The `opc1` and `opc2` fields of moves between a lane and a core register.
fn lane_move(size: NeonSize, lane: u8) -> u32 {
    let lane = lane_bits(size, lane, "vmov");
    let opc = match size {
        NeonSize::S8 => 0b1000 | lane,
        NeonSize::S16 => 0b0001 | (lane << 1),
        _ => lane << 2,
    };
    ((opc >> 2) << 21) | ((opc & 3) << 5)
}

/// `vmov.<s|u><size> rt, dn[lane]` -- VMOV (scalar to Arm core register), encodings A1
/// and T1.
///
/// Extends the lane to 32 bits.
#[derive(Clone, Copy, Debug)]
pub struct NeonGetLane {
    /// Whether to extend with zeros instead of the sign.
    pub unsigned: bool,
    /// The size of the lanes: 8 or 16 bits.
    pub size: NeonSize,
    /// The destination register.
    pub rt: Gpr,
    /// The source register.
    pub n: DReg,
    /// The index of the lane.
    pub lane: u8,
}

impl NeonGetLane {
    /// encoding A1.
    fn a1(&self) -> u32 {
        debug_assert!(matches!(self.size, NeonSize::S8 | NeonSize::S16));
        COND_AL
            | 0x0e10_0b10
            | (u32::from(self.unsigned) << 23)
            | lane_move(self.size, self.lane)
            | vn(self.n)
            | (self.rt.bits() << 12)
    }

    /// T32 encoding: the A32 word with the condition field `1110`.
    fn t_same(&self) -> Thumb {
        Thumb::Wide(self.a1())
    }
}
impl_encode!(NeonGetLane, a1, t_same);

/// `vmov.<size> dd[lane], rt` -- VMOV (Arm core register to scalar), encodings A1 and
/// T1.
///
/// Leaves the other lanes unchanged.
#[derive(Clone, Copy, Debug)]
pub struct NeonSetLane {
    /// The size of the lanes: 8, 16 or 32 bits.
    pub size: NeonSize,
    /// The register to change.
    pub d: DReg,
    /// The index of the lane.
    pub lane: u8,
    /// The source register.
    pub rt: Gpr,
}

impl NeonSetLane {
    /// encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | 0x0e00_0b10
            | lane_move(self.size, self.lane)
            | vn(self.d)
            | (self.rt.bits() << 12)
    }

    /// T32 encoding: the A32 word with the condition field `1110`.
    fn t_same(&self) -> Thumb {
        Thumb::Wide(self.a1())
    }
}
impl_encode!(NeonSetLane, a1, t_same);

/// `vmov.i8 dd, #imm` or `vmov.i64 dd, #imm` -- VMOV (immediate), encodings A1 and T1
/// with `Q` = 0.
#[derive(Clone, Copy, Debug)]
pub struct NeonVmovImm {
    /// The destination register.
    pub d: DReg,
    /// The value, see [`NeonVmovImm::is_encodable`].
    pub value: u64,
}

impl NeonVmovImm {
    /// Whether `value` consists of eight equal bytes, or only of bytes that are `0x00`
    /// or `0xff`.
    pub fn is_encodable(value: u64) -> bool {
        Self::encode_value(value).is_some()
    }

    /// The `op` bit and the immediate.
    fn encode_value(value: u64) -> Option<(u32, u32)> {
        let bytes = value.to_le_bytes();
        if bytes.iter().all(|b| *b == bytes[0]) {
            Some((0, u32::from(bytes[0])))
        } else if bytes.iter().all(|b| matches!(b, 0 | 0xff)) {
            let bit = |(i, b): (usize, &u8)| u32::from(b & 1) << i;
            Some((1, bytes.iter().enumerate().map(bit).sum()))
        } else {
            None
        }
    }

    /// encoding A1.
    fn a1(&self) -> u32 {
        let (op, imm8) = Self::encode_value(self.value).expect("an encodable value");
        0xf280_0e10
            | (op << 5)
            | ((imm8 >> 7) << 24)
            | (((imm8 >> 4) & 7) << 16)
            | (imm8 & 0xf)
            | vd(self.d)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_data(self.a1())
    }
}
impl_encode!(NeonVmovImm, a1, t1);

/// `vld1.8 {dd}, [rn]` -- VLD1 (multiple single elements), encodings A1 and T1.
///
/// Loads eight bytes. Unlike `vldr` this works with any alignment.
#[derive(Clone, Copy, Debug)]
pub struct NeonVld1 {
    /// The destination register.
    pub d: DReg,
    /// The address.
    pub rn: Gpr,
}

impl NeonVld1 {
    /// encoding A1.
    fn a1(&self) -> u32 {
        0xf420_070f | vd(self.d) | (self.rn.bits() << 16)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_memory(self.a1())
    }
}
impl_encode!(NeonVld1, a1, t1);

/// `vst1.8 {dd}, [rn]` -- VST1 (multiple single elements), encodings A1 and T1.
///
/// Stores eight bytes. Unlike `vstr` this works with any alignment.
#[derive(Clone, Copy, Debug)]
pub struct NeonVst1 {
    /// The source register.
    pub d: DReg,
    /// The address.
    pub rn: Gpr,
}

impl NeonVst1 {
    /// encoding A1.
    fn a1(&self) -> u32 {
        0xf400_070f | vd(self.d) | (self.rn.bits() << 16)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        t32_memory(self.a1())
    }
}
impl_encode!(NeonVst1, a1, t1);
