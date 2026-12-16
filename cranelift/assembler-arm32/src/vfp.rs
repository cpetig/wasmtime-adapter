//! VFPv3/VFPv4 floating-point instructions.
//!
//! Operands of instructions that exist in both precisions are given as
//! [`FReg`]s; all operands of one instruction must use the same precision.

use crate::{COND_AL, Cond, DReg, FReg, Gpr, SReg, impl_encode};

fn same_precision(regs: &[FReg]) {
    debug_assert!(
        regs.iter().all(|r| r.is_double() == regs[0].is_double()),
        "mixed-precision VFP operands: {regs:?}"
    );
}

/// Three-register VFP arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Vfp3Op {
    Vadd,
    Vsub,
    Vmul,
    Vdiv,
}

/// `vadd`/`vsub`/`vmul`/`vdiv.f32/.f64 vd, vn, vm` -- VADD, VSUB, VMUL, VDIV,
/// ARM ARM encoding A2 (VFP).
#[derive(Clone, Copy, Debug)]
pub struct Vfp3 {
    /// The operation.
    pub op: Vfp3Op,
    /// The destination register.
    pub d: FReg,
    /// The first operand.
    pub n: FReg,
    /// The second operand.
    pub m: FReg,
}

impl Vfp3 {
    /// ARM ARM encoding A2.
    fn a2(&self) -> u32 {
        same_precision(&[self.d, self.n, self.m]);
        // The F32 base word; the double-precision form adds the `sz` bit.
        let base = match self.op {
            Vfp3Op::Vadd => 0xee30_0a00,
            Vfp3Op::Vsub => 0xee30_0a40,
            Vfp3Op::Vmul => 0xee20_0a00,
            Vfp3Op::Vdiv => 0xee80_0a00,
        };
        let (vd, d) = self.d.split();
        let (vn, n) = self.n.split();
        let (vm, m) = self.m.split();
        base | self.d.sz() | (vn << 16) | (vd << 12) | (d << 22) | (n << 7) | (m << 5) | vm
    }
}
impl_encode!(Vfp3, a2);

/// Two-register VFP operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum Vfp2Op {
    Vmov,
    Vneg,
    Vabs,
    Vsqrt,
}

/// `vmov`/`vneg`/`vabs`/`vsqrt.f32/.f64 vd, vm` -- VMOV (register), VNEG, VABS,
/// VSQRT, ARM ARM encoding A2 (VFP).
#[derive(Clone, Copy, Debug)]
pub struct Vfp2 {
    /// The operation.
    pub op: Vfp2Op,
    /// The destination register.
    pub d: FReg,
    /// The source register.
    pub m: FReg,
}

impl Vfp2 {
    /// ARM ARM encoding A2.
    fn a2(&self) -> u32 {
        same_precision(&[self.d, self.m]);
        let base = match self.op {
            Vfp2Op::Vmov => 0xeeb0_0a40,
            Vfp2Op::Vneg => 0xeeb1_0a40,
            Vfp2Op::Vabs => 0xeeb0_0ac0,
            Vfp2Op::Vsqrt => 0xeeb1_0ac0,
        };
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        base | self.d.sz() | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(Vfp2, a2);

/// `vldr vd, [rn, #+/-imm]` -- VLDR, ARM ARM encoding A1 (double) / A2
/// (single). The offset must be a multiple of 4 with magnitude below 1024.
#[derive(Clone, Copy, Debug)]
pub struct Vldr {
    /// The destination register.
    pub d: FReg,
    /// The base register.
    pub rn: Gpr,
    /// The signed byte offset.
    pub offset: i32,
}

impl Vldr {
    /// ARM ARM encodings A1 (double) and A2 (single).
    fn a2(&self) -> u32 {
        vldr_vstr(true, self.d, self.rn, self.offset)
    }
}
impl_encode!(Vldr, a2);

/// `vstr vd, [rn, #+/-imm]` -- VSTR, ARM ARM encoding A1 (double) / A2
/// (single). The offset must be a multiple of 4 with magnitude below 1024.
#[derive(Clone, Copy, Debug)]
pub struct Vstr {
    /// The source register.
    pub d: FReg,
    /// The base register.
    pub rn: Gpr,
    /// The signed byte offset.
    pub offset: i32,
}

impl Vstr {
    /// ARM ARM encodings A1 (double) and A2 (single).
    fn a2(&self) -> u32 {
        vldr_vstr(false, self.d, self.rn, self.offset)
    }
}
impl_encode!(Vstr, a2);

fn vldr_vstr(load: bool, vd: FReg, rn: Gpr, offset: i32) -> u32 {
    let base = (if load { 0xed90_0a00 } else { 0xed80_0a00 }) | vd.sz();
    assert!(offset % 4 == 0, "arm32 vldr/vstr offset must be 4-aligned");
    let (base, mag) = if offset < 0 {
        (base & !0x0080_0000, offset.unsigned_abs() / 4)
    } else {
        (base, (offset as u32) / 4)
    };
    assert!(mag < 256, "arm32 vldr/vstr offset out of range");
    let (vd, d) = vd.split();
    base | (rn.bits() << 16) | (vd << 12) | (d << 22) | mag
}

/// `vmov sn, rt` -- VMOV (between Arm core register and single-precision
/// register), ARM ARM encoding A1, core-to-VFP direction.
#[derive(Clone, Copy, Debug)]
pub struct VmovToS {
    /// The destination single-precision register.
    pub sn: SReg,
    /// The source core register.
    pub rt: Gpr,
}

impl VmovToS {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vn, n) = self.sn.split();
        COND_AL | 0x0e00_0a10 | (vn << 16) | (self.rt.bits() << 12) | (n << 7)
    }
}
impl_encode!(VmovToS, a1);

/// `vmov rt, sn` -- VMOV (between Arm core register and single-precision
/// register), ARM ARM encoding A1, VFP-to-core direction.
#[derive(Clone, Copy, Debug)]
pub struct VmovFromS {
    /// The destination core register.
    pub rt: Gpr,
    /// The source single-precision register.
    pub sn: SReg,
}

impl VmovFromS {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vn, n) = self.sn.split();
        COND_AL | 0x0e10_0a10 | (vn << 16) | (self.rt.bits() << 12) | (n << 7)
    }
}
impl_encode!(VmovFromS, a1);

/// `vmov dm, rt, rt2` -- VMOV (between two Arm core registers and a
/// doubleword register), ARM ARM encoding A1, core-to-VFP direction.
#[derive(Clone, Copy, Debug)]
pub struct VmovToD {
    /// The destination double-precision register.
    pub dm: DReg,
    /// The core register holding the low word.
    pub rt: Gpr,
    /// The core register holding the high word.
    pub rt2: Gpr,
}

impl VmovToD {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vm, m) = self.dm.split();
        COND_AL | 0x0c40_0b10 | (self.rt2.bits() << 16) | (self.rt.bits() << 12) | (m << 5) | vm
    }
}
impl_encode!(VmovToD, a1);

/// `vmov rt, rt2, dm` -- VMOV (between two Arm core registers and a
/// doubleword register), ARM ARM encoding A1, VFP-to-core direction.
#[derive(Clone, Copy, Debug)]
pub struct VmovFromD {
    /// The core register receiving the low word.
    pub rt: Gpr,
    /// The core register receiving the high word.
    pub rt2: Gpr,
    /// The source double-precision register.
    pub dm: DReg,
}

impl VmovFromD {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vm, m) = self.dm.split();
        COND_AL | 0x0c50_0b10 | (self.rt2.bits() << 16) | (self.rt.bits() << 12) | (m << 5) | vm
    }
}
impl_encode!(VmovFromD, a1);

/// `vmrs APSR_nzcv, fpscr` -- VMRS, ARM ARM encoding A1 (moves the VFP flags to
/// the APSR).
#[derive(Clone, Copy, Debug)]
pub struct VmrsApsr;

impl VmrsApsr {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        0xeef1_fa10
    }
}
impl_encode!(VmrsApsr, a1);

/// `vcmp.f32/.f64 vd, vm` -- VCMP (non-signaling), ARM ARM encoding A1/A2.
#[derive(Clone, Copy, Debug)]
pub struct Vcmp {
    /// The first operand.
    pub d: FReg,
    /// The second operand.
    pub m: FReg,
}

impl Vcmp {
    /// ARM ARM encoding A1 (double) / A2 (single).
    fn a1(&self) -> u32 {
        same_precision(&[self.d, self.m]);
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        (0xeeb4_0a40 | self.d.sz()) | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(Vcmp, a1);

/// `vcvt.f64.f32 dd, sm` -- VCVT (between double-precision and single-precision),
/// ARM ARM encoding A1 (promote).
#[derive(Clone, Copy, Debug)]
pub struct VcvtF32ToF64 {
    /// The destination.
    pub d: DReg,
    /// The source.
    pub m: SReg,
}

impl VcvtF32ToF64 {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        0xeeb7_0ac0 | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(VcvtF32ToF64, a1);

/// `vcvt.f32.f64 sd, dm` -- VCVT (between double-precision and single-precision),
/// ARM ARM encoding A1 (demote).
#[derive(Clone, Copy, Debug)]
pub struct VcvtF64ToF32 {
    /// The destination.
    pub d: SReg,
    /// The source.
    pub m: DReg,
}

impl VcvtF64ToF32 {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        0xeeb7_0bc0 | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(VcvtF64ToF32, a1);

/// `vcvt.s32/.u32.f32/.f64 sd, vm` (round toward zero) -- VCVT (between
/// floating-point and integer), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct VcvtToInt {
    /// Signed (`s32`) rather than unsigned (`u32`) result.
    pub signed: bool,
    /// The destination (an integer held in a single-precision register).
    pub d: SReg,
    /// The floating-point source.
    pub m: FReg,
}

impl VcvtToInt {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let sign = if self.signed { 0x1_0000 } else { 0 };
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        (0xeebc_0ac0 | sign | self.m.sz()) | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(VcvtToInt, a1);

/// `vcvt.f32/.f64.s32/.u32 vd, sm` -- VCVT (between floating-point and
/// integer), ARM ARM encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct VcvtFromInt {
    /// Signed (`s32`) rather than unsigned (`u32`) source.
    pub signed: bool,
    /// The floating-point destination.
    pub d: FReg,
    /// The source (an integer held in a single-precision register).
    pub m: SReg,
}

impl VcvtFromInt {
    /// ARM ARM encoding A1.
    fn a1(&self) -> u32 {
        let sign = if self.signed { 0x80 } else { 0 };
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        (0xeeb8_0a40 | sign | self.d.sz()) | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(VcvtFromInt, a1);

/// `vmov<cond>.f64 dd, dm` -- a conditional double-register move, VMOV
/// (register), ARM ARM encoding A2.
#[derive(Clone, Copy, Debug)]
pub struct VmovF64Cond {
    /// The condition under which the move happens.
    pub cond: Cond,
    /// The destination.
    pub d: DReg,
    /// The source.
    pub m: DReg,
}

impl VmovF64Cond {
    /// ARM ARM encoding A2.
    fn a2(&self) -> u32 {
        let (vd, d) = self.d.split();
        let (vm, m) = self.m.split();
        self.cond.a32() | 0x0eb0_0b40 | (vd << 12) | (d << 22) | (m << 5) | vm
    }
}
impl_encode!(VmovF64Cond, a2);

/// `vminnm`/`vmaxnm.f32/.f64 vd, vn, vm` -- VMINNM/VMAXNM (ARMv8, always
/// unconditional), ARM ARM (DDI 0487) encoding A1.
#[derive(Clone, Copy, Debug)]
pub struct VminmaxNm {
    /// `vmaxnm` rather than `vminnm`.
    pub max: bool,
    /// The destination register.
    pub d: FReg,
    /// The first operand.
    pub n: FReg,
    /// The second operand.
    pub m: FReg,
}

impl VminmaxNm {
    /// Encoding A1 (VFP, ARMv8).
    fn a1(&self) -> u32 {
        same_precision(&[self.d, self.n, self.m]);
        let op = if self.max { 0 } else { 0x40 };
        let (vd, d) = self.d.split();
        let (vn, n) = self.n.split();
        let (vm, m) = self.m.split();
        (0xfe80_0a00 | op | self.d.sz())
            | (vn << 16)
            | (vd << 12)
            | (d << 22)
            | (n << 7)
            | (m << 5)
            | vm
    }
}
impl_encode!(VminmaxNm, a1);
