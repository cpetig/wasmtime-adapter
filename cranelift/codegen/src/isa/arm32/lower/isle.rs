//! ISLE integration glue code for arm32 lowering.

// Pull in the ISLE generated code.
pub mod generated_code;
use generated_code::MInst;

// Types that the generated ISLE code refers to via `use super::*`.
use crate::ir::condcodes::{FloatCC, IntCC};
use crate::ir::immediates::*;
use crate::ir::types::*;
use crate::ir::{
    BlockCall, ExternalName, Inst, InstructionData, MemFlags, Opcode, TrapCode, Value, ValueList,
};
use crate::isa::arm32::Arm32Backend;
use crate::isa::arm32::inst::{ALUOp, CmpOp, Cond, ExtOp, ShiftOp};
#[expect(
    unused_imports,
    reason = "used on other backends, used here to suppress warning elsewhere"
)]
use crate::machinst::isle::UnwindInst as _;
use crate::machinst::isle::*;
use crate::machinst::{
    ArgPair, CallArgList, CallInfo, CallRetList, InstOutput, Lower, MachInst, MachLabel, RetPair,
    VCodeConstant, VCodeConstantData, VCodeInst,
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use cranelift_assembler_arm32 as asm;
use regalloc2::PReg;

type BoxedSliceArgPair = Box<[ArgPair]>;
type BoxedSliceRetPair = Box<[RetPair]>;
type VecMachLabel = Vec<MachLabel>;
type BoxCallInfo = Box<CallInfo<ExternalName>>;
type BoxCallIndInfo = Box<CallInfo<Reg>>;

/// The ISLE lowering context for arm32.
pub(crate) struct Arm32IsleContext<'a, 'b, I, B>
where
    I: VCodeInst,
    B: LowerBackend,
{
    pub lower_ctx: &'a mut Lower<'b, I>,
    pub backend: &'a B,
}

impl<'a, 'b> Arm32IsleContext<'a, 'b, MInst, Arm32Backend> {
    fn new(lower_ctx: &'a mut Lower<'b, MInst>, backend: &'a Arm32Backend) -> Self {
        Self { lower_ctx, backend }
    }

    pub(crate) fn dfg(&self) -> &crate::ir::DataFlowGraph {
        &self.lower_ctx.f.dfg
    }

    /// Emit a single 32-bit shift `op rd, rm, #amount` (1 <= amount <= 31).
    fn shift_raw(&mut self, op: ShiftOp, rm: Reg, amount: u8) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ShiftImm { op, rd, rm, amount });
        rd.to_reg()
    }

    /// Emit `mls rd, rn, rm, ra` (`rd = ra - rn * rm`).
    fn mls_raw(&mut self, rn: Reg, rm: Reg, ra: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Mls { rd, rn, rm, ra });
        rd.to_reg()
    }

    /// Emit `orr rd, a, b`.
    fn orr_raw(&mut self, a: Reg, b: Reg) -> Reg {
        self.alu_raw(ALUOp::Orr, false, a, b)
    }

    /// Whether `val` is encodable as a data-processing immediate in the
    /// instruction set being emitted (A32 rotated or T32 modified immediate).
    fn dp_imm_encodable(&self, val: u32) -> bool {
        asm::encodable(val, self.backend.mode())
    }

    /// Emit `op rd, rn, #imm` (the immediate must be encodable).
    fn alu_imm_raw(&mut self, op: ALUOp, rn: Reg, imm: u32) -> Reg {
        debug_assert!(self.dp_imm_encodable(imm));
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::AluRRImm { op, rd, rn, imm });
        rd.to_reg()
    }

    /// Emit `op{s} rd, rn, rm` into a fresh register (which is returned).
    fn alu_raw(&mut self, op: ALUOp, set_flags: bool, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let inst = if set_flags {
            MInst::AluRRRFlags { op, rd, rn, rm }
        } else {
            MInst::AluRRR { op, rd, rn, rm }
        };
        self.lower_ctx.emit(inst);
        rd.to_reg()
    }

    /// Widen a narrow (i8/i16) comparison operand to a full 32-bit register,
    /// sign- or zero-extending per `signed`. i32 (and anything wider) is
    /// returned unchanged.
    fn extend_for_cmp(&mut self, ty: Type, signed: bool, r: Reg) -> Reg {
        let op = match (ty, signed) {
            (I8, true) => ExtOp::Sxtb,
            (I8, false) => ExtOp::Uxtb,
            (I16, true) => ExtOp::Sxth,
            (I16, false) => ExtOp::Uxth,
            _ => return r,
        };
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ExtRR { op, rd, rm: r });
        rd.to_reg()
    }

    /// Emit `op rd, rm, #amount` (an immediate shift) into a fresh register.
    fn shift_imm_raw(&mut self, op: ShiftOp, rm: Reg, amount: u8) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ShiftImm { op, rd, rm, amount });
        rd.to_reg()
    }

    /// `v` negated when `s` (0 or -1) is -1: `(v ^ s) - s`.
    fn negate_if(&mut self, v: Reg, s: Reg) -> Reg {
        let t = self.alu_raw(ALUOp::Eor, false, v, s);
        self.alu_raw(ALUOp::Sub, false, t, s)
    }

    /// Conditionally negate the 64-bit value `(lo, hi)`: given `s`, which is
    /// all-ones or zero, computes `(x ^ s) - s`.
    fn negate64_if(&mut self, lo: Reg, hi: Reg, s: Reg) -> (Reg, Reg) {
        let lo = self.alu_raw(ALUOp::Eor, false, lo, s);
        let hi = self.alu_raw(ALUOp::Eor, false, hi, s);
        let lo = self.alu_raw(ALUOp::Sub, true, lo, s);
        let hi = self.alu_raw(ALUOp::Sbc, false, hi, s);
        (lo, hi)
    }

    /// Emit `cmp divisor, #0; trapif eq, int_divz`.
    fn emit_divz_check(&mut self, divisor: Reg) {
        self.lower_ctx.emit(MInst::CmpRImm {
            op: CmpOp::Cmp,
            rn: divisor,
            imm: 0,
        });
        self.lower_ctx.emit(MInst::TrapIf {
            cond: Cond::Eq,
            code: TrapCode::INTEGER_DIVISION_BY_ZERO,
        });
    }
}

impl generated_code::Context for Arm32IsleContext<'_, '_, MInst, Arm32Backend> {
    isle_lower_prelude_methods!();

    fn emit(&mut self, inst: &MInst) -> Unit {
        self.lower_ctx.emit(inst.clone());
    }

    fn lower_br_table(&mut self, index: Reg, targets: &[MachLabel]) -> Unit {
        let tmp = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::BrTable {
            index,
            tmp,
            targets: targets.to_vec(),
        });
    }

    fn gen_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
        defs: CallRetList,
        patchable: bool,
    ) -> BoxCallInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);
        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, None, patchable),
        )
    }

    fn gen_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
        defs: CallRetList,
    ) -> BoxCallIndInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);
        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, None, false),
        )
    }

    /// Materialize a 32-bit constant into a register with the shortest sequence.
    fn gen_constant(&mut self, val: u64) -> Reg {
        let val = val as u32;
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let inst = if self.dp_imm_encodable(val) {
            MInst::MovRotImm { rd, imm: val }
        } else if self.dp_imm_encodable(!val) {
            MInst::MvnRotImm { rd, imm: !val }
        } else if val >> 16 == 0 {
            MInst::Movw { rd, imm16: val }
        } else {
            MInst::MovImm {
                rd,
                imm: u64::from(val),
            }
        };
        self.lower_ctx.emit(inst);
        rd.to_reg()
    }

    /// Succeeds, giving the low 32 bits of `val`, if they are encodable as a
    /// data-processing immediate in the instruction set being emitted.
    fn u64_to_dp_imm(&mut self, val: u64) -> Option<u32> {
        let val = val as u32;
        self.dp_imm_encodable(val).then_some(val)
    }

    /// The high 32 bits of a 64-bit constant.
    fn u64_high32(&mut self, val: u64) -> u64 {
        val >> 32
    }

    /// Zero-extend a u32 to u64.
    fn u32_to_u64(&mut self, val: u32) -> u64 {
        u64::from(val)
    }

    /// The offset of the high word of a 64-bit memory access.
    fn offset32_plus4(&mut self, offset: Offset32) -> i32 {
        i32::from(offset) + 4
    }

    /// Shift/rotate a 64-bit `(lo, hi)` pair by a constant amount, emitting the
    /// funnel-shift sequence. Only Lsl/Lsr/Asr are supported.
    fn gen_i64_shift_imm(&mut self, op: &ShiftOp, x: ValueRegs, amount: u64) -> ValueRegs {
        let n = (amount & 63) as u8;
        let xlo = x.regs()[0];
        let xhi = x.regs()[1];
        if n == 0 {
            return ValueRegs::two(xlo, xhi);
        }
        match *op {
            ShiftOp::Lsl => {
                if n < 32 {
                    let lo = self.shift_raw(ShiftOp::Lsl, xlo, n);
                    let hi_hi = self.shift_raw(ShiftOp::Lsl, xhi, n);
                    let hi_lo = self.shift_raw(ShiftOp::Lsr, xlo, 32 - n);
                    let hi = self.orr_raw(hi_hi, hi_lo);
                    ValueRegs::two(lo, hi)
                } else {
                    let zero = self.gen_constant(0);
                    let hi = if n == 32 {
                        xlo
                    } else {
                        self.shift_raw(ShiftOp::Lsl, xlo, n - 32)
                    };
                    ValueRegs::two(zero, hi)
                }
            }
            ShiftOp::Lsr => {
                if n < 32 {
                    let hi = self.shift_raw(ShiftOp::Lsr, xhi, n);
                    let lo_lo = self.shift_raw(ShiftOp::Lsr, xlo, n);
                    let lo_hi = self.shift_raw(ShiftOp::Lsl, xhi, 32 - n);
                    let lo = self.orr_raw(lo_lo, lo_hi);
                    ValueRegs::two(lo, hi)
                } else {
                    let zero = self.gen_constant(0);
                    let lo = if n == 32 {
                        xhi
                    } else {
                        self.shift_raw(ShiftOp::Lsr, xhi, n - 32)
                    };
                    ValueRegs::two(lo, zero)
                }
            }
            ShiftOp::Asr => {
                if n < 32 {
                    let hi = self.shift_raw(ShiftOp::Asr, xhi, n);
                    let lo_lo = self.shift_raw(ShiftOp::Lsr, xlo, n);
                    let lo_hi = self.shift_raw(ShiftOp::Lsl, xhi, 32 - n);
                    let lo = self.orr_raw(lo_lo, lo_hi);
                    ValueRegs::two(lo, hi)
                } else {
                    // The high word becomes all sign bits; the low word is the
                    // old high word arithmetically shifted by `n - 32`.
                    let hi = self.shift_raw(ShiftOp::Asr, xhi, 31);
                    let lo = if n == 32 {
                        xhi
                    } else {
                        self.shift_raw(ShiftOp::Asr, xhi, n - 32)
                    };
                    ValueRegs::two(lo, hi)
                }
            }
            ShiftOp::Ror => {
                // A rotate by 32 or more swaps the halves first.
                let (a, b) = if n >= 32 { (xhi, xlo) } else { (xlo, xhi) };
                let m = n & 31;
                if m == 0 {
                    return ValueRegs::two(a, b);
                }
                let lo_a = self.shift_raw(ShiftOp::Lsr, a, m);
                let lo_b = self.shift_raw(ShiftOp::Lsl, b, 32 - m);
                let hi_b = self.shift_raw(ShiftOp::Lsr, b, m);
                let hi_a = self.shift_raw(ShiftOp::Lsl, a, 32 - m);
                let lo = self.orr_raw(lo_a, lo_b);
                let hi = self.orr_raw(hi_b, hi_a);
                ValueRegs::two(lo, hi)
            }
        }
    }

    /// Shift/rotate by a constant, applying Cranelift's modulo-width semantics.
    /// A masked amount of zero becomes a plain register move.
    fn gen_shift_imm(&mut self, op: &ShiftOp, rm: Reg, amount: u64) -> Reg {
        let amount = (amount & 31) as u8;
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let inst = if amount == 0 {
            MInst::MovReg { rd, rm }
        } else {
            MInst::ShiftImm {
                op: *op,
                rd,
                rm,
                amount,
            }
        };
        self.lower_ctx.emit(inst);
        rd.to_reg()
    }

    /// Whether the hardware integer-divide instructions may be used.
    fn use_idiv(&mut self) -> bool {
        self.backend.has_idiv()
    }

    fn fp_reg(&mut self) -> Reg {
        crate::isa::arm32::inst::regs::fp_reg()
    }

    fn sp_reg(&mut self) -> Reg {
        crate::isa::arm32::inst::regs::stack_reg()
    }

    /// Widen a narrow (i8/i16) value to 32 bits.
    fn extend_narrow(&mut self, ty: Type, signed: bool, r: Reg) -> Reg {
        self.extend_for_cmp(ty, signed, r)
    }

    /// The opposite of a condition.
    fn cond_invert(&mut self, cond: &Cond) -> Cond {
        cond.invert()
    }

    /// Two's-complement negation of a shift/rotate amount.
    fn u64_neg(&mut self, val: u64) -> u64 {
        val.wrapping_neg()
    }

    /// `x % y` (unsigned) with a divide-by-zero check: `x - (x / y) * y`.
    fn gen_urem(&mut self, x: Reg, y: Reg) -> Reg {
        let q = self.gen_udiv(x, y);
        self.mls_raw(q, y, x)
    }

    /// `x % y` (signed) with a divide-by-zero check. `INT_MIN % -1` needs no
    /// special case: `sdiv` wraps to `INT_MIN`, and `INT_MIN - INT_MIN * -1`
    /// is 0.
    fn gen_srem(&mut self, x: Reg, y: Reg) -> Reg {
        self.emit_divz_check(y);
        let q = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::SDiv {
            rd: q,
            rn: x,
            rm: y,
        });
        self.mls_raw(q.to_reg(), y, x)
    }

    /// 64-bit divide or remainder, open-coded with the `UDivRem64` loop.
    ///
    /// Traps on a zero divisor and (for a signed divide) on `INT64_MIN / -1`.
    /// Signed operations divide the magnitudes and then fix up the signs:
    /// the quotient is negated if the operand signs differ, the remainder
    /// takes the sign of the dividend (so `INT64_MIN % -1` is 0).
    fn gen_div64(&mut self, signed: bool, rem: bool, x: ValueRegs, y: ValueRegs) -> ValueRegs {
        let (xlo, xhi) = (x.regs()[0], x.regs()[1]);
        let (ylo, yhi) = (y.regs()[0], y.regs()[1]);

        // Trap if the divisor is zero.
        let _ = self.alu_raw(ALUOp::Orr, true, ylo, yhi);
        self.lower_ctx.emit(MInst::TrapIf {
            cond: Cond::Eq,
            code: TrapCode::INTEGER_DIVISION_BY_ZERO,
        });

        let (mut nlo, mut nhi, mut dlo, mut dhi) = (xlo, xhi, ylo, yhi);
        let (mut sn, mut sd) = (None, None);
        if signed {
            if !rem {
                // Overflow only for `INT64_MIN / -1`: trap when
                // `(xlo | (xhi ^ INT_MIN)) | (ylo & yhi) + 1` is zero.
                let t = self.alu_imm_raw(ALUOp::Eor, xhi, 0x8000_0000);
                let t = self.alu_raw(ALUOp::Orr, false, t, xlo);
                let u = self.alu_raw(ALUOp::And, false, ylo, yhi);
                let u = self.alu_imm_raw(ALUOp::Add, u, 1);
                let _ = self.alu_raw(ALUOp::Orr, true, t, u);
                self.lower_ctx.emit(MInst::TrapIf {
                    cond: Cond::Eq,
                    code: TrapCode::INTEGER_OVERFLOW,
                });
            }
            let s1 = self.shift_raw(ShiftOp::Asr, xhi, 31);
            let s2 = self.shift_raw(ShiftOp::Asr, yhi, 31);
            (nlo, nhi) = self.negate64_if(xlo, xhi, s1);
            (dlo, dhi) = self.negate64_if(ylo, yhi, s2);
            sn = Some(s1);
            sd = Some(s2);
        }

        let q_lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let q_hi = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let r_lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let r_hi = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let cnt = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let tmp = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::UDivRem64 {
            q_lo,
            q_hi,
            r_lo,
            r_hi,
            n_lo: nlo,
            n_hi: nhi,
            d_lo: dlo,
            d_hi: dhi,
            cnt,
            tmp,
            fast: self.backend.has_idiv(),
        });

        let (lo, hi) = if rem {
            (r_lo.to_reg(), r_hi.to_reg())
        } else {
            (q_lo.to_reg(), q_hi.to_reg())
        };
        if !signed {
            return ValueRegs::two(lo, hi);
        }
        let sign = if rem {
            sn.unwrap()
        } else {
            self.alu_raw(ALUOp::Eor, false, sn.unwrap(), sd.unwrap())
        };
        let (lo, hi) = self.negate64_if(lo, hi, sign);
        ValueRegs::two(lo, hi)
    }

    /// Emit the compare sequence for a 64-bit `icmp` and return the ARM
    /// condition code that tests its result.
    ///
    /// A 64-bit `subs`/`sbcs` sets N, V and C correctly for the full value but
    /// its Z flag only reflects the high word, so it's only usable for the
    /// conditions that don't depend on Z (lt/ge/lo/hs). The gt/le/hi/ls forms
    /// are obtained by swapping the operands, and eq/ne use a separate
    /// `eor`/`eor`/`orrs` reduction.
    fn lower_icmp_i64(&mut self, cc: &IntCC, a: ValueRegs, b: ValueRegs) -> Cond {
        let (alo, ahi) = (a.regs()[0], a.regs()[1]);
        let (blo, bhi) = (b.regs()[0], b.regs()[1]);
        match cc {
            IntCC::Equal | IntCC::NotEqual => {
                let tlo = self.alu_raw(ALUOp::Eor, false, alo, blo);
                let thi = self.alu_raw(ALUOp::Eor, false, ahi, bhi);
                // `orrs` sets Z iff both halves are equal, i.e. a == b.
                let _ = self.alu_raw(ALUOp::Orr, true, tlo, thi);
                if matches!(cc, IntCC::Equal) {
                    Cond::Eq
                } else {
                    Cond::Ne
                }
            }
            _ => {
                // (lo1, hi1) - (lo2, hi2), then test `cond`.
                let (lo1, hi1, lo2, hi2, cond) = match cc {
                    IntCC::SignedLessThan => (alo, ahi, blo, bhi, Cond::Lt),
                    IntCC::SignedGreaterThanOrEqual => (alo, ahi, blo, bhi, Cond::Ge),
                    IntCC::SignedGreaterThan => (blo, bhi, alo, ahi, Cond::Lt),
                    IntCC::SignedLessThanOrEqual => (blo, bhi, alo, ahi, Cond::Ge),
                    IntCC::UnsignedLessThan => (alo, ahi, blo, bhi, Cond::Lo),
                    IntCC::UnsignedGreaterThanOrEqual => (alo, ahi, blo, bhi, Cond::Hs),
                    IntCC::UnsignedGreaterThan => (blo, bhi, alo, ahi, Cond::Lo),
                    IntCC::UnsignedLessThanOrEqual => (blo, bhi, alo, ahi, Cond::Hs),
                    _ => unreachable!(),
                };
                let _ = self.alu_raw(ALUOp::Sub, true, lo1, lo2); // subs
                let _ = self.alu_raw(ALUOp::Sbc, true, hi1, hi2); // sbcs
                cond
            }
        }
    }

    /// Emit the compare for an `icmp` (widening narrow operands per the
    /// comparison's signedness) and return the ARM condition that tests it.
    fn emit_icmp_cmp(&mut self, cc: &IntCC, a: Value, b: Value) -> Cond {
        let ty = self.value_type(a);
        let signed = matches!(
            cc,
            IntCC::SignedLessThan
                | IntCC::SignedGreaterThanOrEqual
                | IntCC::SignedGreaterThan
                | IntCC::SignedLessThanOrEqual
        );
        // Compare with a constant: `cmp rn, #imm`, or `cmn rn, #-imm`, when
        // the constant (extended as the register would be) is encodable.
        // `cmn` yields the same flags as `cmp` except for a zero constant,
        // which is encodable as it is.
        if let Some(c) = self.lower_ctx.get_value_as_source_or_const(b).constant {
            let imm = match (ty, signed) {
                (I8, true) => c as u8 as i8 as i32 as u32,
                (I8, false) => c as u8 as u32,
                (I16, true) => c as u16 as i16 as i32 as u32,
                (I16, false) => c as u16 as u32,
                _ => c as u32,
            };
            let cmp = if self.dp_imm_encodable(imm) {
                Some((CmpOp::Cmp, imm))
            } else if self.dp_imm_encodable(imm.wrapping_neg()) {
                Some((CmpOp::Cmn, imm.wrapping_neg()))
            } else {
                None
            };
            if let Some((op, imm)) = cmp {
                let ra = self.put_in_reg(a);
                let ra = self.extend_for_cmp(ty, signed, ra);
                self.lower_ctx.emit(MInst::CmpRImm { op, rn: ra, imm });
                return self.cond_from_intcc(cc);
            }
        }
        let ra = self.put_in_reg(a);
        let ra = self.extend_for_cmp(ty, signed, ra);
        let rb = self.put_in_reg(b);
        let rb = self.extend_for_cmp(ty, signed, rb);
        self.lower_ctx.emit(MInst::CmpRR {
            op: CmpOp::Cmp,
            rn: ra,
            rm: rb,
        });
        self.cond_from_intcc(cc)
    }

    /// `udiv` with a divide-by-zero trap check.
    fn gen_udiv(&mut self, x: Reg, y: Reg) -> Reg {
        self.emit_divz_check(y);
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::UDiv { rd, rn: x, rm: y });
        rd.to_reg()
    }

    /// Divide or remainder without the hardware divide: the trap checks,
    /// then the `UDivRem32` loop on the magnitudes, with the sign applied
    /// afterwards for signed operations.
    fn gen_div32_soft(&mut self, signed: bool, rem: bool, x: Reg, y: Reg) -> Reg {
        self.emit_divz_check(y);
        let (mut n, mut d, mut sign) = (x, y, None);
        if signed {
            if !rem {
                // As in `gen_sdiv`: trap on `INT_MIN / -1`.
                let t1 = self.alu_imm_raw(ALUOp::Eor, x, 0x8000_0000);
                let t2 = self.alu_imm_raw(ALUOp::Add, y, 1);
                let _ = self.alu_raw(ALUOp::Orr, true, t1, t2);
                self.lower_ctx.emit(MInst::TrapIf {
                    cond: Cond::Eq,
                    code: TrapCode::INTEGER_OVERFLOW,
                });
            }
            // `|v|` is `(v ^ s) - s` with `s = v >> 31` (arithmetic); `|INT_MIN|`
            // is 2^31 as an unsigned value, as needed.
            let sx = self.shift_imm_raw(ShiftOp::Asr, x, 31);
            let sy = self.shift_imm_raw(ShiftOp::Asr, y, 31);
            n = self.negate_if(x, sx);
            d = self.negate_if(y, sy);
            // The remainder has the dividend's sign, the quotient the product
            // of both signs.
            sign = Some(if rem {
                sx
            } else {
                self.alu_raw(ALUOp::Eor, false, sx, sy)
            });
        }
        let q = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let r = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let cnt = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let tmp = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::UDivRem32 {
            q,
            r,
            n,
            d,
            cnt,
            tmp,
        });
        let result = if rem { r.to_reg() } else { q.to_reg() };
        match sign {
            Some(s) => self.negate_if(result, s),
            None => result,
        }
    }

    /// `sdiv` with divide-by-zero and `INT_MIN / -1` overflow trap checks.
    fn gen_sdiv(&mut self, x: Reg, y: Reg) -> Reg {
        self.emit_divz_check(y);
        // Overflow occurs only for `INT_MIN / -1`, i.e. when both
        // `x ^ INT_MIN == 0` and `y + 1 == 0`; OR the two together and trap when
        // the result is zero.
        let int_min = 0x8000_0000;
        let t1 = self.alu_imm_raw(ALUOp::Eor, x, int_min);
        let one = 1;
        let t2 = self.alu_imm_raw(ALUOp::Add, y, one);
        let _ = self.alu_raw(ALUOp::Orr, true, t1, t2); // orrs (sets Z on overflow)
        self.lower_ctx.emit(MInst::TrapIf {
            cond: Cond::Eq,
            code: TrapCode::INTEGER_OVERFLOW,
        });
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::SDiv { rd, rn: x, rm: y });
        rd.to_reg()
    }

    fn cond_from_intcc(&mut self, cc: &IntCC) -> Cond {
        match cc {
            IntCC::Equal => Cond::Eq,
            IntCC::NotEqual => Cond::Ne,
            IntCC::SignedLessThan => Cond::Lt,
            IntCC::SignedGreaterThanOrEqual => Cond::Ge,
            IntCC::SignedGreaterThan => Cond::Gt,
            IntCC::SignedLessThanOrEqual => Cond::Le,
            IntCC::UnsignedLessThan => Cond::Lo,
            IntCC::UnsignedGreaterThanOrEqual => Cond::Hs,
            IntCC::UnsignedGreaterThan => Cond::Hi,
            IntCC::UnsignedLessThanOrEqual => Cond::Ls,
        }
    }
}

/// The main entry point for lowering with ISLE.
pub(crate) fn lower(
    lower_ctx: &mut Lower<MInst>,
    backend: &Arm32Backend,
    inst: Inst,
) -> Option<InstOutput> {
    let mut isle_ctx = Arm32IsleContext::new(lower_ctx, backend);
    generated_code::constructor_lower(&mut isle_ctx, inst)
}

/// The main entry point for branch lowering with ISLE.
pub(crate) fn lower_branch(
    lower_ctx: &mut Lower<MInst>,
    backend: &Arm32Backend,
    branch: Inst,
    targets: &[MachLabel],
) -> Option<()> {
    let mut isle_ctx = Arm32IsleContext::new(lower_ctx, backend);
    generated_code::constructor_lower_branch(&mut isle_ctx, branch, targets)
}
