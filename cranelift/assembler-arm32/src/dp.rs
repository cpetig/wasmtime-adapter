//! Data-processing instructions (Arm ARM section A8.8, "Data-processing").

use crate::{
    COND_AL, Gpr, Mode, Thumb, encode_modified_imm, encode_thumb_modified_imm, impl_encode,
    t32_uncond, wide,
};

/// The 4-bit data-processing opcode.
///
/// - `And`/`Eor`/`Orr`/`Bic` (and-not): bitwise operations.
/// - `Add`/`Adc` (with carry): add.
/// - `Sub`/`Sbc` (with carry): subtract `op2` from `rn`.
/// - `Rsb`/`Rsc` (reverse, with carry): subtract `rn` from `op2`.
/// - `Mov`: copies `op2`.
/// - `Mvn`: copies the bitwise complement of `op2`.
/// - `Tst` (and), `Teq` (xor), `Cmp` (subtract) and `Cmn` (add): only set the
///   flags and discard the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm mnemonics")]
pub enum DpOp {
    And,
    Eor,
    Sub,
    Rsb,
    Add,
    Adc,
    Sbc,
    Rsc,
    Tst,
    Teq,
    Cmp,
    Cmn,
    Orr,
    Mov,
    Bic,
    Mvn,
}

impl DpOp {
    /// The opcode field (bits 24:21).
    pub fn opcode(self) -> u32 {
        match self {
            DpOp::And => 0b0000,
            DpOp::Eor => 0b0001,
            DpOp::Sub => 0b0010,
            DpOp::Rsb => 0b0011,
            DpOp::Add => 0b0100,
            DpOp::Adc => 0b0101,
            DpOp::Sbc => 0b0110,
            DpOp::Rsc => 0b0111,
            DpOp::Tst => 0b1000,
            DpOp::Teq => 0b1001,
            DpOp::Cmp => 0b1010,
            DpOp::Cmn => 0b1011,
            DpOp::Orr => 0b1100,
            DpOp::Mov => 0b1101,
            DpOp::Bic => 0b1110,
            DpOp::Mvn => 0b1111,
        }
    }
}

impl DpOp {
    /// The T32 opcode field (bits 24:21) of the data-processing
    /// (modified immediate / shifted register) encodings,
    /// together with whether the instruction is a compare-like one
    /// (`rd = 1111`, `S = 1`) and whether it is a move (`rn = 1111`).
    ///
    /// - `MOV`: `ORR` with `rn = pc`.
    /// - `MVN`: `ORN` with `rn = pc`.
    /// - `TST`/`TEQ`/`CMN`/`CMP`: `AND`/`EOR`/`ADD`/`SUB` with `rd = pc` and
    ///   `S = 1`.
    fn t32(self) -> (u32, bool, bool) {
        match self {
            DpOp::And => (0b0000, false, false),
            DpOp::Tst => (0b0000, true, false),
            DpOp::Bic => (0b0001, false, false),
            DpOp::Orr => (0b0010, false, false),
            DpOp::Mov => (0b0010, false, true),
            DpOp::Mvn => (0b0011, false, true),
            DpOp::Eor => (0b0100, false, false),
            DpOp::Teq => (0b0100, true, false),
            DpOp::Add => (0b1000, false, false),
            DpOp::Cmn => (0b1000, true, false),
            DpOp::Adc => (0b1010, false, false),
            DpOp::Sbc => (0b1011, false, false),
            DpOp::Sub => (0b1101, false, false),
            DpOp::Cmp => (0b1101, true, false),
            DpOp::Rsb => (0b1110, false, false),
            DpOp::Rsc => panic!("no T32 encoding of RSC"),
        }
    }
}

/// The type of an immediate or register shift.
///
/// Logical shift left/right, arithmetic shift right (sign-filling),
/// rotate right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(missing_docs, reason = "standard Arm shift mnemonics")]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftKind {
    /// The 2-bit `type` field (bits 6:5).
    pub fn bits(self) -> u32 {
        match self {
            ShiftKind::Lsl => 0b00,
            ShiftKind::Lsr => 0b01,
            ShiftKind::Asr => 0b10,
            ShiftKind::Ror => 0b11,
        }
    }
}

/// A constant shift applied to a register operand (`imm5` and `type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shift {
    /// The shift type.
    pub kind: ShiftKind,
    /// The 5-bit shift amount field
    /// (an amount of 0 with `Lsr`/`Asr` means 32; with `Ror` it means `rrx`).
    pub amount: u8,
}

impl Shift {
    /// No shift (`lsl #0`).
    pub const NONE: Shift = Shift {
        kind: ShiftKind::Lsl,
        amount: 0,
    };
    /// Rotate right with extend (`ror #0`).
    pub const RRX: Shift = Shift {
        kind: ShiftKind::Ror,
        amount: 0,
    };
}

/// `<op>{s} rd, rn, #imm` -- data processing (immediate).
/// A32 encoding A1, T32 modified-immediate encodings
/// (T1: AND/BIC/ORR/MVN/EOR/TEQ/TST/CMN/ADC/SBC, T2: MOV/CMP/RSB, T3: ADD/SUB);
/// T32 `ADD`/`SUB` without `S` fall back to the 12-bit plain immediate encoding
/// T4 (`ADDW`/`SUBW`) when `imm` is not a modified immediate but is below 4096.
///
/// `imm` is the constant *value*; it must be encodable in the mode used
/// (see [`encodable`](crate::encodable) and [`DpImm::can_encode`]).
/// Unused register operands (`rn` of `mov`/`mvn`, `rd` of `cmp`/`tst`/...)
/// must be `r0`.
///
/// Computes `rd = rn <op> imm` (`rd = imm` for `mov`, `rd = !imm` for `mvn`;
/// `cmp`/`cmn`/`tst`/`teq` only set flags).
/// With `s` the N, Z, C and V flags are updated (for logical operations C comes
/// from the immediate's rotation and V is kept).
#[derive(Clone, Copy, Debug)]
pub struct DpImm {
    /// The operation (`Rsc` has no T32 encoding).
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The constant value.
    pub imm: u32,
}

impl DpImm {
    /// Whether `imm` can be encoded in `mode` for this operation.
    pub fn can_encode(&self, mode: Mode) -> bool {
        match mode {
            Mode::A32 => encode_modified_imm(self.imm).is_some(),
            _ => encode_thumb_modified_imm(self.imm).is_some() || self.plain12().is_some(),
        }
    }

    /// The 12-bit plain immediate usable by T4 (`addw`/`subw`).
    fn plain12(&self) -> Option<u32> {
        (matches!(self.op, DpOp::Add | DpOp::Sub) && !self.s && self.imm < 0x1000)
            .then_some(self.imm)
    }

    /// encoding A1.
    fn a1(&self) -> u32 {
        let imm12 = encode_modified_imm(self.imm)
            .unwrap_or_else(|| panic!("{:#x} is not an A32 modified immediate", self.imm));
        COND_AL
            | (1 << 25)
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | imm12
    }

    /// ARMv7-M / ARMv7-A modified-immediate encoding
    /// (T1, T2 or T3 depending on the operation, see above),
    /// or T4 (`ADDW`/`SUBW`, plain 12-bit immediate).
    fn t1(&self) -> Thumb {
        let split = |imm12: u32| ((imm12 >> 11) & 1, (imm12 >> 8) & 7, imm12 & 0xff);
        if let Some(imm12) = encode_thumb_modified_imm(self.imm) {
            let (opc, cmp, mov) = self.op.t32();
            let (i, imm3, imm8) = split(imm12);
            let s = u32::from(self.s || cmp);
            let rn = if mov { 15 } else { self.rn.bits() };
            let rd = if cmp { 15 } else { self.rd.bits() };
            wide(
                0xf000 | (i << 10) | (opc << 5) | (s << 4) | rn,
                (imm3 << 12) | (rd << 8) | imm8,
            )
        } else if let Some(imm) = self.plain12() {
            // ADDW: 11110 i 1 00000 Rn / SUBW: 11110 i 1 01010 Rn.
            let base = if self.op == DpOp::Add { 0xf200 } else { 0xf2a0 };
            let (i, imm3, imm8) = split(imm);
            wide(
                base | (i << 10) | self.rn.bits(),
                (imm3 << 12) | (self.rd.bits() << 8) | imm8,
            )
        } else {
            panic!("{:#x} is not a T32 modified immediate", self.imm)
        }
    }
}
impl DpImm {
    /// 16-bit encodings.
    ///
    /// The data-processing encodings that set the flags
    /// (`adds`, `subs`, `movs`, `rsbs`) are exactly the 32-bit `s` forms,
    /// and are also used for the forms without `s`
    /// when `flags_dead` says nothing reads the flags afterwards.
    /// `cmp` always sets them.
    /// `add`/`sub` of `sp` do not touch the flags and are always allowed.
    fn narrow(&self, flags_dead: bool) -> Option<u16> {
        let fl = self.s || flags_dead;
        let imm = self.imm;
        let (rd, rn) = (self.rd, self.rn);
        match self.op {
            DpOp::Cmp if rn.is_low() && imm < 256 => Some((0x2800 | (rn.bits() << 8) | imm) as u16),
            DpOp::Mov if fl && rd.is_low() && imm < 256 => {
                Some((0x2000 | (rd.bits() << 8) | imm) as u16)
            }
            DpOp::Add | DpOp::Sub => {
                let add = self.op == DpOp::Add;
                if !self.s && imm == 0 && rd != Gpr::PC && rn != Gpr::PC {
                    // `add rd, rn, #0` is a register move (MOV T1, no flags).
                    return Some(
                        (0x4600 | ((rd.bits() >> 3) << 7) | (rn.bits() << 3) | (rd.bits() & 7))
                            as u16,
                    );
                }
                if !self.s && rd == Gpr::SP && rn == Gpr::SP && imm % 4 == 0 && imm < 512 {
                    // ADD/SUB (SP plus/minus immediate) T2.
                    let base: u32 = if add { 0xb000 } else { 0xb080 };
                    return Some((base | (imm / 4)) as u16);
                }
                if !self.s && add && rd.is_low() && rn == Gpr::SP && imm % 4 == 0 && imm < 1024 {
                    // ADD (SP plus immediate) T1.
                    return Some((0xa800 | (rd.bits() << 8) | (imm / 4)) as u16);
                }
                if !(fl && rd.is_low() && rn.is_low()) {
                    return None;
                }
                if imm < 8 {
                    // ADDS/SUBS T1: imm3.
                    let base: u32 = if add { 0x1c00 } else { 0x1e00 };
                    Some((base | (imm << 6) | (rn.bits() << 3) | rd.bits()) as u16)
                } else if rd == rn && imm < 256 {
                    // ADDS/SUBS T2: imm8.
                    let base: u32 = if add { 0x3000 } else { 0x3800 };
                    Some((base | (rd.bits() << 8) | imm) as u16)
                } else {
                    None
                }
            }
            // RSBS rd, rn, #0 (negate).
            DpOp::Rsb if fl && imm == 0 && rd.is_low() && rn.is_low() => {
                Some((0x4240 | (rn.bits() << 3) | rd.bits()) as u16)
            }
            _ => None,
        }
    }
}
impl_encode!(DpImm, a1, t1, narrow narrow);

/// `<op>{s} rd, rn, rm{, <shift> #imm}` -- data processing (register), encoding
/// A1 (T32: the shifted-register encodings T1 to T3, or the 16-bit MOV
/// (register) T1) of ADD/SUB/AND/.../MOV/MVN/CMP (register) and the
/// immediate-shift forms `lsl`/`lsr`/`asr`/`ror`/`rrx` (which are `mov` with a
/// shift).
///
/// Computes `rd = rn <op> shift(rm)`:
/// `rm` is shifted by the constant `shift` before the operation
/// (`mov` with a shift is the `lsl`/`lsr`/`asr`/`ror`/`rrx` instruction).
/// With `s` the flags are updated; `cmp`/`cmn`/`tst`/`teq` only set flags.
#[derive(Clone, Copy, Debug)]
pub struct DpReg {
    /// The operation.
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The (shifted) second operand register.
    pub rm: Gpr,
    /// The constant shift applied to `rm`.
    pub shift: Shift,
}

impl DpReg {
    /// encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | ((u32::from(self.shift.amount) & 0x1f) << 7)
            | (self.shift.kind.bits() << 5)
            | self.rm.bits()
    }
}
impl DpReg {
    /// Whether this is a plain `mov rd, rm` (no flags, no shift).
    fn is_plain_mov(&self) -> bool {
        self.op == DpOp::Mov && !self.s && self.shift == Shift::NONE
    }

    /// ARMv7-M / ARMv7-A shifted-register encoding
    /// (32-bit; T1, T2 or T3 depending on the operation);
    /// a plain `mov rd, rm` uses the 16-bit MOV (register) encoding T1 instead,
    /// as the wide form is unpredictable with `sp` operands.
    fn t2(&self) -> Thumb {
        if self.is_plain_mov() {
            let (rd, rm) = (self.rd.bits(), self.rm.bits());
            return Thumb::Narrow(
                0x4600 | ((rd >> 3) << 7) as u16 | (rm << 3) as u16 | (rd & 7) as u16,
            );
        }
        let (opc, cmp, mov) = self.op.t32();
        let s = u32::from(self.s || cmp);
        let rn = if mov { 15 } else { self.rn.bits() };
        let rd = if cmp { 15 } else { self.rd.bits() };
        let amount = u32::from(self.shift.amount) & 0x1f;
        wide(
            0xea00 | (opc << 5) | (s << 4) | rn,
            ((amount >> 2) << 12)
                | (rd << 8)
                | ((amount & 3) << 6)
                | (self.shift.kind.bits() << 4)
                | self.rm.bits(),
        )
    }
}
impl DpReg {
    /// 16-bit encodings; see [`DpImm`]'s for when the flag-setting ones are
    /// used.
    /// `add rdn, rm` (T2) does not touch the flags.
    fn narrow(&self, flags_dead: bool) -> Option<u16> {
        let fl = self.s || flags_dead;
        let (rd, rn, rm) = (self.rd, self.rn, self.rm);
        let all_low = rd.is_low() && rn.is_low() && rm.is_low();
        let low_halves =
            |base: u32, rm: Gpr, rdn: Gpr| Some((base | (rm.bits() << 3) | rdn.bits()) as u16);
        if self.shift != Shift::NONE {
            if self.op == DpOp::Mov && fl && rd.is_low() && rm.is_low() {
                // LSLS/LSRS/ASRS (immediate) T1.
                let base: u32 = match self.shift.kind {
                    ShiftKind::Lsl => 0x0000,
                    ShiftKind::Lsr => 0x0800,
                    ShiftKind::Asr => 0x1000,
                    ShiftKind::Ror => return None,
                };
                let imm5 = u32::from(self.shift.amount) & 0x1f;
                return Some((base | (imm5 << 6) | (rm.bits() << 3) | rd.bits()) as u16);
            }
            return None;
        }
        match self.op {
            DpOp::Add if !self.s => {
                // ADD (register) T2: `add rdn, rm`, flags untouched. `sp` and
                // `pc` are left to the wide encoding.
                let (dn, m) = if rd == rn {
                    (rd, rm)
                } else if rd == rm {
                    (rd, rn)
                } else {
                    return self.narrow_add_sub(fl, all_low);
                };
                let ok = |r: Gpr| r != Gpr::SP && r != Gpr::PC;
                if ok(dn) && ok(m) {
                    Some(
                        (0x4400 | ((dn.bits() >> 3) << 7) | (m.bits() << 3) | (dn.bits() & 7))
                            as u16,
                    )
                } else {
                    None
                }
            }
            DpOp::Add | DpOp::Sub => self.narrow_add_sub(fl, all_low),
            DpOp::And | DpOp::Eor | DpOp::Adc | DpOp::Orr if fl && all_low => {
                let base: u32 = match self.op {
                    DpOp::And => 0x4000,
                    DpOp::Eor => 0x4040,
                    DpOp::Adc => 0x4140,
                    _ => 0x4300,
                };
                // Commutative: either source may be the destination.
                if rd == rn {
                    low_halves(base, rm, rd)
                } else if rd == rm {
                    low_halves(base, rn, rd)
                } else {
                    None
                }
            }
            DpOp::Sbc | DpOp::Bic if fl && all_low && rd == rn => {
                low_halves(if self.op == DpOp::Sbc { 0x4180 } else { 0x4380 }, rm, rd)
            }
            DpOp::Mvn if fl && rd.is_low() && rm.is_low() => low_halves(0x43c0, rm, rd),
            // Compares always set the flags.
            DpOp::Cmp | DpOp::Cmn | DpOp::Tst if rn.is_low() && rm.is_low() => {
                let base: u32 = match self.op {
                    DpOp::Cmp => 0x4280,
                    DpOp::Cmn => 0x42c0,
                    _ => 0x4200,
                };
                low_halves(base, rm, rn)
            }
            // CMP (register) T2, for when one register is high (but not pc).
            DpOp::Cmp if rn != Gpr::PC && rm != Gpr::PC => {
                Some((0x4500 | ((rn.bits() >> 3) << 7) | (rm.bits() << 3) | (rn.bits() & 7)) as u16)
            }
            _ => None,
        }
    }

    /// `adds`/`subs` (register) T1, all registers low.
    fn narrow_add_sub(&self, fl: bool, all_low: bool) -> Option<u16> {
        (fl && all_low && matches!(self.op, DpOp::Add | DpOp::Sub)).then(|| {
            let base: u32 = if self.op == DpOp::Add { 0x1800 } else { 0x1a00 };
            (base | (self.rm.bits() << 6) | (self.rn.bits() << 3) | self.rd.bits()) as u16
        })
    }
}
impl_encode!(DpReg, a1, t2, narrow narrow);

/// `<op>{s} rd, rn, rm, <shift> rs` -- data processing (register-shifted
/// register), encoding A1; T32 has only encoding T2 of LSL/LSR/ASR/ROR
/// (register), i.e. `mov` with a register shift.
///
/// As [`DpReg`], but `rm` is shifted by the amount in the low byte of `rs`
/// (a register-controlled shift).
#[derive(Clone, Copy, Debug)]
pub struct DpRegShiftedReg {
    /// The operation.
    pub op: DpOp,
    /// Set the condition flags.
    pub s: bool,
    /// The destination register.
    pub rd: Gpr,
    /// The first operand register.
    pub rn: Gpr,
    /// The shifted register.
    pub rm: Gpr,
    /// The shift type.
    pub kind: ShiftKind,
    /// The register holding the shift amount.
    pub rs: Gpr,
}

impl DpRegShiftedReg {
    /// encoding A1.
    fn a1(&self) -> u32 {
        COND_AL
            | (self.op.opcode() << 21)
            | (u32::from(self.s) << 20)
            | (self.rn.bits() << 16)
            | (self.rd.bits() << 12)
            | (self.rs.bits() << 8)
            | (self.kind.bits() << 5)
            | (1 << 4)
            | self.rm.bits()
    }
}
impl DpRegShiftedReg {
    /// ARMv7-M / ARMv7-A encoding T2 of `LSL`/`LSR`/`ASR`/`ROR (register)`
    /// (`mov` with a register shift).
    /// T32 has no other register-shifted register data-processing form:
    /// any other operation panics.
    fn t2(&self) -> Thumb {
        assert!(
            self.op == DpOp::Mov,
            "no T32 encoding of DpRegShiftedReg with {:?} (only register shifts, i.e. Mov)",
            self.op
        );
        wide(
            0xfa00 | (self.kind.bits() << 5) | (u32::from(self.s) << 4) | self.rm.bits(),
            0xf000 | (self.rd.bits() << 8) | self.rs.bits(),
        )
    }
}
impl DpRegShiftedReg {
    /// 16-bit encodings T1 of `lsls`/`lsrs`/`asrs`/`rors` (register),
    /// which set the flags (see [`DpImm`]'s) and have `rd == rm`.
    fn narrow(&self, flags_dead: bool) -> Option<u16> {
        let base: u32 = match self.kind {
            ShiftKind::Lsl => 0x4080,
            ShiftKind::Lsr => 0x40c0,
            ShiftKind::Asr => 0x4100,
            ShiftKind::Ror => 0x41c0,
        };
        (self.op == DpOp::Mov
            && (self.s || flags_dead)
            && self.rd == self.rm
            && self.rd.is_low()
            && self.rs.is_low())
        .then(|| (base | (self.rs.bits() << 3) | self.rd.bits()) as u16)
    }
}
impl_encode!(DpRegShiftedReg, a1, t2, narrow narrow);

/// `mov<cond> rd, rm` -- a conditional register move (MOV (register), encodings
/// A1 and T1).
#[derive(Clone, Copy, Debug)]
pub struct MovRegCond {
    /// The condition under which the move happens.
    pub cond: crate::Cond,
    /// The destination register.
    pub rd: Gpr,
    /// The source register.
    pub rm: Gpr,
}

impl MovRegCond {
    /// encoding A1.
    fn a1(&self) -> u32 {
        self.cond.a32() | 0x01a0_0000 | (self.rd.bits() << 12) | self.rm.bits()
    }
}
impl MovRegCond {
    /// ARMv6K+ / ARMv7-M encoding T1 (16-bit `mov rd, rm`, no flags).
    /// The condition must be `Al` in T32: use an `IT` block.
    fn t1(&self) -> Thumb {
        t32_uncond(self.cond, "MovRegCond");
        let (rd, rm) = (self.rd.bits(), self.rm.bits());
        Thumb::Narrow(0x4600 | ((rd >> 3) << 7) as u16 | (rm << 3) as u16 | (rd & 7) as u16)
    }
}
impl_encode!(MovRegCond, a1, t1);

/// `mov<cond> rd, #imm` -- a conditional immediate move (MOV (immediate),
/// encodings A1 and T2, and the 16-bit T1 in the narrow T32 modes).
/// `imm` must be a modified immediate in A32,
/// and below 256 or a Thumb modified immediate in T32.
#[derive(Clone, Copy, Debug)]
pub struct MovImmCond {
    /// The condition under which the move happens.
    pub cond: crate::Cond,
    /// The destination register.
    pub rd: Gpr,
    /// The constant.
    pub imm: u32,
}

impl MovImmCond {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let imm12 = encode_modified_imm(self.imm)
            .unwrap_or_else(|| panic!("{:#x} is not an A32 modified immediate", self.imm));
        self.cond.a32() | 0x03a0_0000 | (self.rd.bits() << 12) | imm12
    }
}
impl MovImmCond {
    /// ARMv6T2+ / ARMv7-M encoding T2 (32-bit, modified immediate, no flags).
    /// The condition must be `Al` in T32: use an `IT` block.
    fn t2(&self) -> Thumb {
        t32_uncond(self.cond, "MovImmCond");
        DpImm {
            op: DpOp::Mov,
            s: false,
            rd: self.rd,
            rn: Gpr(0),
            imm: self.imm,
        }
        .t1()
    }

    /// 16-bit encoding T1 of `mov rd, #imm8`:
    /// it sets the flags *outside* an `IT` block,
    /// so (since a conditional instruction is always in one)
    /// it is the right encoding here and leaves them alone.
    fn narrow(&self, _flags_dead: bool) -> Option<u16> {
        (self.rd.is_low() && self.imm < 256)
            .then(|| (0x2000 | (self.rd.bits() << 8) | self.imm) as u16)
    }
}
impl_encode!(MovImmCond, a1, t2, narrow narrow);

/// `nop` (NOP, encodings A1 and T2, ARMv6K and later).
#[derive(Clone, Copy, Debug)]
pub struct Nop;

impl Nop {
    /// encoding A1.
    fn a1(&self) -> u32 {
        COND_AL | 0x0320_f000
    }
}
impl Nop {
    /// ARMv6T2+ / ARMv7-M encoding T2 (`nop.w`, 32-bit).
    fn t2(&self) -> Thumb {
        wide(0xf3af, 0x8000)
    }
}
impl_encode!(Nop, a1, t2);

/// `add rd, rd, pc` -- ADD (register) with the program counter as the second
/// operand.
/// In A32 this is encoding A1 (`pc` reads as this instruction's address + 8);
/// in T32 it is the 16-bit encoding T2 (`pc` reads as the address + 4),
/// as the 32-bit form is unpredictable with `pc` operands.
#[derive(Clone, Copy, Debug)]
pub struct AddPc {
    /// The destination (and first operand) register; not `pc`.
    pub rd: Gpr,
}

impl AddPc {
    /// encoding A1.
    fn a1(&self) -> u32 {
        DpReg {
            op: DpOp::Add,
            s: false,
            rd: self.rd,
            rn: self.rd,
            rm: Gpr::PC,
            shift: Shift::NONE,
        }
        .a1()
    }
}
impl AddPc {
    /// ARMv6T2+ / ARMv7-M encoding T2 (16-bit).
    fn t2(&self) -> Thumb {
        let rd = self.rd.bits();
        Thumb::Narrow(0x4400 | ((rd >> 3) << 7) as u16 | (15 << 3) | (rd & 7) as u16)
    }
}
impl_encode!(AddPc, a1, t2);

/// `udf #imm16` -- permanently undefined (UDF, encoding A1; T32 encoding T1 for
/// `imm16 < 256`, else T2).
#[derive(Clone, Copy, Debug)]
pub struct Udf {
    /// The 16-bit immediate.
    pub imm16: u16,
}

impl Udf {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let imm = u32::from(self.imm16);
        0xe7f0_00f0 | ((imm >> 4) << 8) | (imm & 0xf)
    }
}
impl Udf {
    /// Encoding T1 (16-bit `udf #imm8`, `0xDExx`) when `imm16 < 256`,
    /// else encoding T2 (32-bit, `imm4:imm12`).
    fn t1(&self) -> Thumb {
        let imm = u32::from(self.imm16);
        if imm < 0x100 {
            Thumb::Narrow(0xde00 | imm as u16)
        } else {
            wide(0xf7f0 | (imm >> 12), 0xa000 | (imm & 0xfff))
        }
    }
}
impl_encode!(Udf, a1, t1);

/// `bkpt #imm8` -- breakpoint (BKPT, encoding A1; T32 encoding T1).
#[derive(Clone, Copy, Debug)]
pub struct Bkpt {
    /// The immediate, which is ignored by the hardware.
    pub imm: u8,
}

impl Bkpt {
    /// encoding A1.
    fn a1(&self) -> u32 {
        let imm = u32::from(self.imm);
        0xe120_0070 | ((imm >> 4) << 8) | (imm & 0xf)
    }

    /// encoding T1.
    fn t1(&self) -> Thumb {
        Thumb::Narrow(0xbe00 | u16::from(self.imm))
    }
}
impl_encode!(Bkpt, a1, t1);
