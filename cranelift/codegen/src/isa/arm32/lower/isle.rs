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
use crate::isa::arm32::inst::{
    ALUOp, AMode, BfxOp, BitOp, CmpOp, Cond, ExtOp, FpuOp2, FpuOp3, FpuSize, LoadKind, ParAluOp,
    ReturnCallInfo, SatOp, ShiftOp, StoreKind, VfpArgs,
};
#[expect(
    unused_imports,
    reason = "used on other backends, used here to suppress warning elsewhere"
)]
use crate::machinst::isle::UnwindInst as _;
use crate::machinst::isle::*;
use crate::machinst::{
    ArgPair, CallArgList, CallInfo, CallRetList, InstOutput, Lower, MachInst, MachLabel, RetPair,
    TryCallInfo, VCodeConstant, VCodeConstantData, VCodeInst,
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
type BoxReturnCallInfo = Box<ReturnCallInfo<ExternalName>>;
type BoxReturnCallIndInfo = Box<ReturnCallInfo<Reg>>;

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
    /// Reserve `size` bytes of scratch memory at `[sp, #0]`, for byte
    /// permutations. This is the bottom of the frame, the outgoing-argument
    /// area: below the spill slots, so the register allocator never uses it,
    /// and only written by call sequences, which never interleave with the
    /// instructions using the scratch memory.
    fn reserve_scratch(&mut self, size: u32) {
        self.lower_ctx.abi_mut().accumulate_outgoing_args_size(size);
    }

    fn store_d_sp(&mut self, d: Reg, offset: i64) {
        self.lower_ctx.emit(MInst::FpuStore {
            size: FpuSize::F64,
            rt: d,
            mem: AMode::SPOffset { offset },
        });
    }

    fn load_d_sp(&mut self, offset: i64) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::FpuLoad {
            size: FpuSize::F64,
            rd,
            mem: AMode::SPOffset { offset },
        });
        rd.to_reg()
    }

    fn load_byte(&mut self, mem: AMode) -> Reg {
        let rt = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Load {
            rt,
            mem,
            kind: LoadKind::UByte,
        });
        rt.to_reg()
    }

    fn store_byte_sp(&mut self, rt: Reg, offset: i64) {
        self.lower_ctx.emit(MInst::Store {
            rt,
            mem: AMode::SPOffset { offset },
            kind: StoreKind::Byte,
        });
    }

    /// Apply `f` to each pair of corresponding 32-bit words of two vectors,
    /// giving the words of the result.
    fn vec_map_words(
        &mut self,
        a: ValueRegs,
        b: ValueRegs,
        mut f: impl FnMut(&mut Self, Reg, Reg) -> Reg,
    ) -> ValueRegs {
        let mut halves = [a.regs()[0]; 2];
        for (h, half) in halves.iter_mut().enumerate() {
            let (a0, a1) = self.vec_half_words(a, h as u8);
            let (b0, b1) = self.vec_half_words(b, h as u8);
            let lo = f(self, a0, b0);
            let hi = f(self, a1, b1);
            *half = self.mov_to_d(lo, hi);
        }
        ValueRegs::two(halves[0], halves[1])
    }

    fn mov_to_d(&mut self, lo: Reg, hi: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu64 {
            rd,
            rt_lo: lo,
            rt_hi: hi,
        });
        rd.to_reg()
    }

    fn gpr_const(&mut self, ones: bool) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(if ones {
            MInst::MvnRotImm { rd, imm: 0 }
        } else {
            MInst::MovRotImm { rd, imm: 0 }
        });
        rd.to_reg()
    }

    /// A parallel add/subtract, whose result is discarded when only the GE
    /// flags it sets are wanted.
    fn par_alu(&mut self, op: ParAluOp, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ParAlu { op, rd, rn, rm });
        rd.to_reg()
    }

    /// `sel rd, rn, rm`: each byte from `rn` where its GE flag is set, else
    /// from `rm`.
    fn sel(&mut self, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Sel { rd, rn, rm });
        rd.to_reg()
    }

    /// `rd = cond ? if_true : if_false` on the current NZCV flags.
    fn csel_reg(&mut self, cond: Cond, if_true: Reg, if_false: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::CSel {
            cond,
            rd,
            rn: if_true,
            rm: if_false,
        });
        rd.to_reg()
    }

    fn mvn(&mut self, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MvnReg { rd, rm });
        rd.to_reg()
    }

    /// A 32-bit constant in a register.
    fn gen_u32(&mut self, value: u32) -> Reg {
        <Self as generated_code::Context>::gen_constant(self, u64::from(value))
    }

    fn alu_rrr_raw(&mut self, op: ALUOp, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::AluRRR { op, rd, rn, rm });
        rd.to_reg()
    }

    fn cset(&mut self, cond: Cond) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::CSet { cond, rd });
        rd.to_reg()
    }

    fn cmp_rr(&mut self, rn: Reg, rm: Reg) {
        self.lower_ctx.emit(MInst::CmpRR {
            op: CmpOp::Cmp,
            rn,
            rm,
        });
    }

    /// The parallel subtract whose GE flags are `a >= b` per lane.
    fn par_sub_op(lane_bits: u32, signed: bool) -> ParAluOp {
        match (lane_bits, signed) {
            (8, false) => ParAluOp::Usub8,
            (8, true) => ParAluOp::Ssub8,
            (16, false) => ParAluOp::Usub16,
            (16, true) => ParAluOp::Ssub16,
            _ => unreachable!(),
        }
    }

    /// Move both words of half `half` of a vector to integer registers.
    fn vec_half_words(&mut self, v: ValueRegs, half: u8) -> (Reg, Reg) {
        let lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let hi = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovFromFpu64 {
            rt_lo: lo,
            rt_hi: hi,
            rm: v.regs()[usize::from(half)],
        });
        (lo.to_reg(), hi.to_reg())
    }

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

    /// `vmov r, s` — move an S register's bits into a GPR.
    fn mov_from_s_raw(&mut self, s: Reg) -> Reg {
        let rt = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovFromFpu32 { rt, rm: s });
        rt.to_reg()
    }

    /// `vmov s, r` — move a GPR's bits into an S register.
    fn mov_to_s_raw(&mut self, gpr: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu32 { rd, rt: gpr });
        rd.to_reg()
    }

    /// `vmov rlo, rhi, d` — move a D register's bits into two GPRs.
    fn mov_from_d_raw(&mut self, d: Reg) -> (Reg, Reg) {
        let lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let hi = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovFromFpu64 {
            rt_lo: lo,
            rt_hi: hi,
            rm: d,
        });
        (lo.to_reg(), hi.to_reg())
    }

    /// `vmov d, rlo, rhi` — move two GPRs into a D register.
    fn mov_to_d_raw(&mut self, lo: Reg, hi: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu64 {
            rd,
            rt_lo: lo,
            rt_hi: hi,
        });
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

    /// Conditionally negate the 64-bit value `(lo, hi)`: given `s`, which is
    /// all-ones or zero, computes `(x ^ s) - s`.
    fn negate64_if(&mut self, lo: Reg, hi: Reg, s: Reg) -> (Reg, Reg) {
        let lo = self.alu_raw(ALUOp::Eor, false, lo, s);
        let hi = self.alu_raw(ALUOp::Eor, false, hi, s);
        let lo = self.alu_raw(ALUOp::Sub, true, lo, s);
        let hi = self.alu_raw(ALUOp::Sbc, false, hi, s);
        (lo, hi)
    }

    /// A 64-bit float constant, built from two GPR halves.
    fn f64_const_raw(&mut self, bits: u64) -> Reg {
        let lo = generated_code::Context::gen_constant(self, bits & 0xffff_ffff);
        let hi = generated_code::Context::gen_constant(self, bits >> 32);
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu64 {
            rd,
            rt_lo: lo,
            rt_hi: hi,
        });
        rd.to_reg()
    }

    /// Emit an `f64` three-register VFP operation.
    fn fp_rrr_raw(&mut self, op: FpuOp3, a: Reg, b: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::FpuRRR {
            op,
            size: FpuSize::F64,
            rd,
            rn: a,
            rm: b,
        });
        rd.to_reg()
    }

    /// `vcvt.s32/u32.f64` (round toward zero, saturating, NaN is 0) into a GPR.
    fn fp_to_i32_raw(&mut self, signed: bool, size: FpuSize, x: Reg) -> Reg {
        let s = self.lower_ctx.alloc_tmp(F32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::VcvtToInt {
            signed,
            size,
            rd: s,
            rm: x,
        });
        self.mov_from_s_raw(s.to_reg())
    }

    /// Convert a 32-bit integer in a GPR exactly to an `f64`.
    fn i32_to_f64_raw(&mut self, signed: bool, x: Reg) -> Reg {
        let s = self.mov_to_s_raw(x);
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::VcvtFromInt {
            signed,
            size: FpuSize::F64,
            rd,
            rm: s,
        });
        rd.to_reg()
    }

    /// `vcmp a, b` and trap with `code` if `cond` holds.
    fn fp_trap_if(&mut self, size: FpuSize, a: Reg, b: Reg, cond: Cond, code: TrapCode) {
        self.lower_ctx.emit(MInst::VcmpMrs { size, rn: a, rm: b });
        self.lower_ctx.emit(MInst::TrapIf { cond, code });
    }

    /// `cmp rn, #imm`.
    fn cmp_imm_raw(&mut self, rn: Reg, imm: u32) {
        self.lower_ctx.emit(MInst::CmpRImm {
            op: CmpOp::Cmp,
            rn,
            imm,
        });
    }

    /// `rd = cond ? if_true : if_false` on the current flags.
    fn csel_raw(&mut self, cond: Cond, if_true: Reg, if_false: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::CSel {
            cond,
            rd,
            rn: if_true,
            rm: if_false,
        });
        rd.to_reg()
    }

    /// Convert the `f64` `a` to an unsigned 64-bit integer `(lo, hi)`,
    /// rounding toward zero and saturating (to 0 for NaN and negative values,
    /// to `u64::MAX` for large ones), without branches.
    ///
    /// `hi = trunc(a * 2^-32)` and `lo = trunc(a - hi * 2^32)`; every step but
    /// the truncations is exact, and the saturating 32-bit conversions give
    /// the right clamping for both halves.
    fn f64_to_u64_raw(&mut self, a: Reg) -> (Reg, Reg) {
        let inv = self.f64_const_raw(0x3DF0_0000_0000_0000); // 2^-32
        let scaled = self.fp_rrr_raw(FpuOp3::Vmul, a, inv);
        let hi = self.fp_to_i32_raw(false, FpuSize::F64, scaled);
        let hi_f = self.i32_to_f64_raw(false, hi);
        let two32 = self.f64_const_raw(0x41F0_0000_0000_0000); // 2^32
        let hi_scaled = self.fp_rrr_raw(FpuOp3::Vmul, hi_f, two32);
        let rest = self.fp_rrr_raw(FpuOp3::Vsub, a, hi_scaled);
        let lo = self.fp_to_i32_raw(false, FpuSize::F64, rest);
        (lo, hi)
    }

    /// Float-to-integer conversion (`fcvt_to_{s,u}int{,_sat}`) to `dst` (i32 or
    /// i64) from an `f32` or `f64` in `x`. The non-saturating forms trap on NaN
    /// and on out-of-range inputs.
    fn lower_fcvt_to_int(
        &mut self,
        dst: Type,
        signed: bool,
        sat: bool,
        src: Type,
        x: Reg,
    ) -> ValueRegs {
        if !self.backend.has_fp64() {
            // Only `f32` to `i32` is lowered here (see `fcvt_to_int_supported`).
            debug_assert!(src == F32 && dst == I32);
            return ValueRegs::one(self.lower_fcvt_f32_to_i32(signed, sat, x));
        }
        let x = if src == F32 {
            let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
            self.lower_ctx.emit(MInst::VcvtFF {
                to_f64: true,
                rd,
                rm: x,
            });
            rd.to_reg()
        } else {
            x
        };

        if !sat {
            // Trap on NaN, then on `x` outside the representable range. (The
            // bounds are exclusive except for the i64 lower bound; the
            // truncated value must be in range.)
            self.fp_trap_if(
                FpuSize::F64,
                x,
                x,
                Cond::Vs,
                TrapCode::BAD_CONVERSION_TO_INTEGER,
            );
            let (low, low_cond, high) = match (dst, signed) {
                (I32, true) => (0xC1E0_0000_0020_0000, Cond::Ls, 0x41E0_0000_0000_0000),
                (I32, false) => (0xBFF0_0000_0000_0000, Cond::Ls, 0x41F0_0000_0000_0000),
                (I64, true) => (0xC3E0_0000_0000_0000, Cond::Mi, 0x43E0_0000_0000_0000),
                (I64, false) => (0xBFF0_0000_0000_0000, Cond::Ls, 0x43F0_0000_0000_0000),
                _ => unreachable!(),
            };
            let low = self.f64_const_raw(low);
            self.fp_trap_if(FpuSize::F64, x, low, low_cond, TrapCode::INTEGER_OVERFLOW);
            let high = self.f64_const_raw(high);
            self.fp_trap_if(FpuSize::F64, x, high, Cond::Ge, TrapCode::INTEGER_OVERFLOW);
        }

        if dst == I32 {
            return ValueRegs::one(self.fp_to_i32_raw(signed, FpuSize::F64, x));
        }

        if !signed {
            let (lo, hi) = self.f64_to_u64_raw(x);
            return ValueRegs::two(lo, hi);
        }

        // Signed: convert the magnitude, clamp it when saturating, and then
        // negate according to the sign of the input.
        let (_, xhi) = self.mov_from_d_raw(x);
        let sign = self.shift_raw(ShiftOp::Asr, xhi, 31);
        let abs = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::FpuRR {
            op: FpuOp2::Vabs,
            size: FpuSize::F64,
            rd: abs,
            rm: x,
        });
        let (mut lo, mut hi) = self.f64_to_u64_raw(abs.to_reg());
        if sat {
            // A magnitude of 2^63 or more (`hi < 0` as signed) becomes
            // `i64::MAX` (positive) or the magnitude 2^63 (negative).
            let max_hi = generated_code::Context::gen_constant(self, 0x7fff_ffff);
            let clamp_hi = self.alu_raw(ALUOp::Eor, false, max_hi, sign);
            let clamp_lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
            self.lower_ctx.emit(MInst::MvnReg {
                rd: clamp_lo,
                rm: sign,
            });
            self.cmp_imm_raw(hi, 0);
            lo = self.csel_raw(Cond::Lt, clamp_lo.to_reg(), lo);
            hi = self.csel_raw(Cond::Lt, clamp_hi, hi);
        }
        let (lo, hi) = self.negate64_if(lo, hi, sign);
        ValueRegs::two(lo, hi)
    }

    /// An `f32` constant built from its bit pattern in a GPR.
    fn f32_const_raw(&mut self, bits: u32) -> Reg {
        let r = generated_code::Context::gen_constant(self, u64::from(bits));
        self.mov_to_s_raw(r)
    }

    /// `fcvt_to_{s,u}int{,_sat}` from `f32` to `i32` using single-precision
    /// instructions only: the bounds are exactly representable as `f32`.
    fn lower_fcvt_f32_to_i32(&mut self, signed: bool, sat: bool, x: Reg) -> Reg {
        if !sat {
            self.fp_trap_if(
                FpuSize::F32,
                x,
                x,
                Cond::Vs,
                TrapCode::BAD_CONVERSION_TO_INTEGER,
            );
            // The valid range is [-2^31, 2^31) or (-1, 2^32).
            let (low, low_cond, high) = if signed {
                (0xCF00_0000, Cond::Mi, 0x4F00_0000)
            } else {
                (0xBF80_0000, Cond::Ls, 0x4F80_0000)
            };
            let low = self.f32_const_raw(low);
            self.fp_trap_if(FpuSize::F32, x, low, low_cond, TrapCode::INTEGER_OVERFLOW);
            let high = self.f32_const_raw(high);
            self.fp_trap_if(FpuSize::F32, x, high, Cond::Ge, TrapCode::INTEGER_OVERFLOW);
        }
        self.fp_to_i32_raw(signed, FpuSize::F32, x)
    }

    /// `fcvt_from_{s,u}int` of an i64 into an `f32` using single-precision
    /// instructions only, correctly rounded.
    ///
    /// The magnitude is normalized so that its top set bit is bit 31 of a
    /// 32-bit value `v`, with the bits shifted out folded into bit 0 as a
    /// sticky bit (below the `f32` rounding position, so it can't change the
    /// result of the single, correctly-rounded `vcvt.f32.u32` of `v`). The
    /// result is that times `2^(32 - shift)`, an exact power-of-two scaling
    /// built in a GPR; for a signed input its sign goes into the scale.
    fn lower_fcvt_from_int64_f32(&mut self, signed: bool, x: ValueRegs) -> Reg {
        let (mut lo, mut hi) = (x.regs()[0], x.regs()[1]);
        let mut sign = None;
        if signed {
            let s = self.shift_raw(ShiftOp::Asr, hi, 31);
            (lo, hi) = self.negate64_if(lo, hi, s);
            sign = Some(self.alu_imm_raw(ALUOp::And, s, 0x8000_0000));
        }
        // With a zero high word the value is `lo * 2^32 / 2^32`: move `lo` up
        // and account for it in the scale.
        let zero = generated_code::Context::gen_constant(self, 0);
        let thirty_two = generated_code::Context::gen_constant(self, 32);
        self.cmp_imm_raw(hi, 0);
        let hi = self.csel_raw(Cond::Eq, lo, hi);
        let lo = self.csel_raw(Cond::Eq, zero, lo);
        let adjust = self.csel_raw(Cond::Eq, thirty_two, zero);

        let shift = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::BitRR {
            op: BitOp::Clz,
            rd: shift,
            rm: hi,
        });
        let shift = shift.to_reg();
        let shl = |this: &mut Self, op: ShiftOp, rm: Reg, rs: Reg| {
            let rd = this.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
            this.lower_ctx.emit(MInst::ShiftReg { op, rd, rm, rs });
            rd.to_reg()
        };
        // `(hi:lo) << shift`: `hi_n` is the top word, `lo_n` the rest.
        let comp = self.alu_imm_raw(ALUOp::Rsb, shift, 32);
        let hi_up = shl(self, ShiftOp::Lsl, hi, shift);
        let lo_down = shl(self, ShiftOp::Lsr, lo, comp);
        let hi_n = self.orr_raw(hi_up, lo_down);
        let lo_n = shl(self, ShiftOp::Lsl, lo, shift);
        let one = generated_code::Context::gen_constant(self, 1);
        self.cmp_imm_raw(lo_n, 0);
        let sticky = self.csel_raw(Cond::Ne, one, zero);
        let v = self.orr_raw(hi_n, sticky);

        let s = self.mov_to_s_raw(v);
        let converted = self.lower_ctx.alloc_tmp(F32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::VcvtFromInt {
            signed: false,
            size: FpuSize::F32,
            rd: converted,
            rm: s,
        });

        // The scale `2^(32 - shift - adjust)` as an `f32` bit pattern.
        let total = self.alu_raw(ALUOp::Add, false, shift, adjust);
        let exponent = self.alu_imm_raw(ALUOp::Rsb, total, 127 + 32);
        let mut bits = self.shift_raw(ShiftOp::Lsl, exponent, 23);
        if let Some(sign) = sign {
            bits = self.orr_raw(bits, sign);
        }
        let scale = self.mov_to_s_raw(bits);
        let rd = self.lower_ctx.alloc_tmp(F32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::FpuRRR {
            op: FpuOp3::Vmul,
            size: FpuSize::F32,
            rd,
            rn: converted.to_reg(),
            rm: scale,
        });
        rd.to_reg()
    }

    /// `fcvt_from_{s,u}int` of an i64 into an `f32` or `f64`, correctly rounded.
    ///
    /// The value is `hi * 2^32 + lo` computed in `f64`: both terms are exact
    /// and the sum is rounded once, which is the correct result for `f64`. For
    /// `f32` the second rounding (the `fdemote`) would double-round, so a
    /// value of 2^53 or more first has its low 11 bits folded into a sticky
    /// bit (round-to-odd), which makes the `f64` step exact and keeps the
    /// value on the same side of every `f32` rounding boundary.
    fn lower_fcvt_from_int64(&mut self, dst: Type, signed: bool, x: ValueRegs) -> Reg {
        if !self.backend.has_fp64() {
            debug_assert!(dst == F32);
            return self.lower_fcvt_from_int64_f32(signed, x);
        }
        let (mut lo, hi) = (x.regs()[0], x.regs()[1]);
        if dst == F32 {
            let low_bits = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
            self.lower_ctx.emit(MInst::Bfx {
                op: BfxOp::Ubfx,
                rd: low_bits,
                rn: lo,
                lsb: 0,
                width: 11,
            });
            let zero = generated_code::Context::gen_constant(self, 0);
            let sticky_bit = generated_code::Context::gen_constant(self, 0x800);
            let cleared = self.alu_imm_raw(ALUOp::Bic, lo, 0x700);
            let cleared = self.alu_imm_raw(ALUOp::Bic, cleared, 0xff);
            self.cmp_imm_raw(low_bits.to_reg(), 0);
            let sticky = self.csel_raw(Cond::Ne, sticky_bit, zero);
            let folded = self.orr_raw(cleared, sticky);
            // Fold only when the magnitude is 2^53 or more.
            if signed {
                let biased = self.alu_imm_raw(ALUOp::Add, hi, 0x20_0000);
                self.cmp_imm_raw(biased, 0x40_0000);
            } else {
                self.cmp_imm_raw(hi, 0x20_0000);
            }
            lo = self.csel_raw(Cond::Hs, folded, lo);
        }
        let hi_f = self.i32_to_f64_raw(signed, hi);
        let lo_f = self.i32_to_f64_raw(false, lo);
        let two32 = self.f64_const_raw(0x41F0_0000_0000_0000);
        let hi_scaled = self.fp_rrr_raw(FpuOp3::Vmul, hi_f, two32);
        let sum = self.fp_rrr_raw(FpuOp3::Vadd, hi_scaled, lo_f);
        if dst == F32 {
            let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
            self.lower_ctx.emit(MInst::VcvtFF {
                to_f64: false,
                rd,
                rm: sum,
            });
            rd.to_reg()
        } else {
            sum
        }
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
        try_call_info: Option<TryCallInfo>,
        patchable: bool,
    ) -> BoxCallInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);
        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, patchable),
        )
    }

    fn gen_return_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
    ) -> BoxReturnCallInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);
        let call_conv = self.lower_ctx.abi().call_conv();
        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
            call_conv,
        })
    }

    fn gen_return_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
    ) -> BoxReturnCallIndInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);
        let call_conv = self.lower_ctx.abi().call_conv();
        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
            call_conv,
        })
    }

    fn vfp_args_for_sig_ref(&mut self, sig_ref: SigRef) -> VfpArgs {
        VfpArgs::from_params(&self.lower_ctx.dfg().signatures[sig_ref].params)
    }

    fn gen_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
    ) -> BoxCallIndInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);
        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, false),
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

    /// Whether code is emitted as Thumb-2.
    fn is_thumb(&mut self) -> bool {
        self.backend.is_thumb()
    }

    /// Whether double-precision data-processing instructions may be used.
    fn use_fp64(&mut self) -> bool {
        self.backend.has_fp64()
    }

    /// Whether `fcvt_to_{s,u}int{,_sat}` from `src` to `dst` can be lowered:
    /// without double-precision hardware only `f32` to `i32` can.
    fn fcvt_to_int_supported(&mut self, dst: Type, src: Type) -> bool {
        self.backend.has_fp64() || (src == F32 && dst == I32)
    }

    /// Whether `fcvt_from_{s,u}int` of an i64 to `dst` can be lowered: without
    /// double-precision hardware only `f32` can.
    fn fcvt_from_int64_supported(&mut self, dst: Type) -> bool {
        self.backend.has_fp64() || dst == F32
    }

    /// The D register holding half `index` (0: bytes 0-7, 1: bytes 8-15) of a
    /// vector.
    fn vec_half(&mut self, v: ValueRegs, index: u8) -> Reg {
        v.regs()[usize::from(index)]
    }

    /// The vector `v` with half `index` replaced by `half`.
    fn vec_with_half(&mut self, v: ValueRegs, index: u8, half: Reg) -> ValueRegs {
        let mut regs = [v.regs()[0], v.regs()[1]];
        regs[usize::from(index)] = half;
        ValueRegs::two(regs[0], regs[1])
    }

    /// Word `index` (0-3) of a vector, moved to an integer register.
    fn vec_word(&mut self, v: ValueRegs, index: u8) -> Reg {
        let (lo, hi) = self.vec_half_words(v, index / 2);
        if index % 2 == 0 { lo } else { hi }
    }

    /// The vector `v` with bits `lsb..lsb+width` of word `index` (0-3)
    /// replaced by the low bits of `x` (the whole word for a width of 32).
    fn vec_insert_bits(
        &mut self,
        v: ValueRegs,
        index: u8,
        x: Reg,
        lsb: u8,
        width: u8,
    ) -> ValueRegs {
        let half = index / 2;
        let (lo, hi) = self.vec_half_words(v, half);
        let old = if index % 2 == 0 { lo } else { hi };
        let new = if width == 32 {
            x
        } else {
            let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
            self.lower_ctx.emit(MInst::Bfi {
                rd,
                ri: old,
                rn: x,
                lsb,
                width,
            });
            rd.to_reg()
        };
        let (lo, hi) = if index % 2 == 0 { (new, hi) } else { (lo, new) };
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu64 {
            rd,
            rt_lo: lo,
            rt_hi: hi,
        });
        self.vec_with_half(v, half, rd.to_reg())
    }

    /// The word holding lane `lane` of a vector with `bits`-bit lanes.
    fn lane_word(&mut self, lane: u8, bits: u8) -> u8 {
        ((u32::from(lane) * u32::from(bits)) / 32) as u8
    }

    /// The position of lane `lane` (of `bits` bits) within its word.
    fn lane_lsb(&mut self, lane: u8, bits: u8) -> u8 {
        ((u32::from(lane) * u32::from(bits)) % 32) as u8
    }

    fn u8_as_u64(&mut self, x: u8) -> u64 {
        u64::from(x)
    }

    /// `swizzle`: byte `i` of the result is byte `idx[i]` of `x`, or 0 when
    /// `idx[i]` is 16 or more.
    ///
    /// `x` goes to scratch memory followed by 16 zero bytes, and each index
    /// is clamped to 31 (`usat #5`), so that an out-of-range index reads a
    /// zero. The indices and the result go through scratch memory too.
    fn vec_swizzle(&mut self, x: ValueRegs, idx: ValueRegs) -> ValueRegs {
        const TABLE: i64 = 0; // `x`, then 16 zero bytes.
        const IDX: i64 = 32;
        const OUT: i64 = 48;
        self.reserve_scratch(64);
        self.store_d_sp(x.regs()[0], TABLE);
        self.store_d_sp(x.regs()[1], TABLE + 8);
        self.store_d_sp(idx.regs()[0], IDX);
        self.store_d_sp(idx.regs()[1], IDX + 8);
        let zero = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovRotImm { rd: zero, imm: 0 });
        for off in [16, 20, 24, 28] {
            self.lower_ctx.emit(MInst::Store {
                rt: zero.to_reg(),
                mem: AMode::SPOffset {
                    offset: TABLE + off,
                },
                kind: StoreKind::Word,
            });
        }
        for i in 0..16 {
            let index = self.load_byte(AMode::SPOffset { offset: IDX + i });
            let clamped = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
            self.lower_ctx.emit(MInst::Sat {
                op: SatOp::Usat,
                rd: clamped,
                sat_bits: 5,
                rm: index,
            });
            let byte = self.load_byte(AMode::RegReg {
                rn: crate::isa::arm32::inst::regs::stack_reg(),
                rm: clamped.to_reg(),
            });
            self.store_byte_sp(byte, OUT + i);
        }
        ValueRegs::two(self.load_d_sp(OUT), self.load_d_sp(OUT + 8))
    }

    /// `shuffle` with a constant mask: byte `i` of the result is byte
    /// `mask[i]` of the 32-byte concatenation of `x` and `y`.
    ///
    /// A result half that is a whole half of `x` or `y` is that D register,
    /// and one made of whole 32-bit words is assembled in integer registers.
    /// Anything else copies the bytes through scratch memory.
    fn vec_shuffle(&mut self, x: ValueRegs, y: ValueRegs, mask: u128) -> ValueRegs {
        let m = mask.to_le_bytes();
        let halves = [x.regs()[0], x.regs()[1], y.regs()[0], y.regs()[1]];
        // The source unit (of `size` bytes) that bytes `start..start + size`
        // of the result copy as a whole, if they do.
        let unit = |start: usize, size: usize| -> Option<usize> {
            let first = usize::from(m[start]);
            (first % size == 0 && (0..size).all(|k| usize::from(m[start + k]) == first + k))
                .then_some(first / size)
        };
        let whole_halves = [unit(0, 8), unit(8, 8)];
        let words: Option<[usize; 4]> = (0..4)
            .map(|w| unit(4 * w, 4))
            .collect::<Option<alloc::vec::Vec<_>>>()
            .map(|v| [v[0], v[1], v[2], v[3]]);
        if let [Some(lo), Some(hi)] = whole_halves {
            return ValueRegs::two(halves[lo], halves[hi]);
        }
        if let Some(words) = words {
            let mut source_words: [Option<(Reg, Reg)>; 4] = [None; 4];
            let mut out = [halves[0]; 2];
            for h in 0..2 {
                if let Some(src) = whole_halves[h] {
                    out[h] = halves[src];
                    continue;
                }
                let mut word = |this: &mut Self, w: usize| -> Reg {
                    let src_half = w / 2;
                    let (lo, hi) = *source_words[src_half].get_or_insert_with(|| {
                        let lo = this.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
                        let hi = this.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
                        this.lower_ctx.emit(MInst::MovFromFpu64 {
                            rt_lo: lo,
                            rt_hi: hi,
                            rm: halves[src_half],
                        });
                        (lo.to_reg(), hi.to_reg())
                    });
                    if w % 2 == 0 { lo } else { hi }
                };
                let lo = word(self, words[2 * h]);
                let hi = word(self, words[2 * h + 1]);
                let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
                self.lower_ctx.emit(MInst::MovToFpu64 {
                    rd,
                    rt_lo: lo,
                    rt_hi: hi,
                });
                out[h] = rd.to_reg();
            }
            return ValueRegs::two(out[0], out[1]);
        }
        const TABLE: i64 = 0; // `x`, then `y`.
        const OUT: i64 = 32;
        self.reserve_scratch(48);
        for (k, &half) in halves.iter().enumerate() {
            self.store_d_sp(half, TABLE + 8 * k as i64);
        }
        for i in 0..16 {
            let byte = self.load_byte(AMode::SPOffset {
                offset: TABLE + i64::from(m[i]),
            });
            self.store_byte_sp(byte, OUT + i as i64);
        }
        ValueRegs::two(self.load_d_sp(OUT), self.load_d_sp(OUT + 8))
    }

    /// `icmp` on integer vectors: all-ones lanes where `a cc b`, else zero.
    ///
    /// 8/16-bit lanes: a parallel subtract sets a GE flag per byte where
    /// `a >= b` (or `b >= a` with the operands swapped, or `0 >= a ^ b`,
    /// i.e. equal, for (in)equality), and `sel` picks all-ones or zero
    /// bytes by it. 32-bit lanes: `cmp` and a conditional select per word.
    /// 64-bit lanes: the 64-bit compare per half.
    fn vec_icmp(&mut self, cc: &IntCC, ty: Type, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let ones = self.gpr_const(true);
        let zero = self.gpr_const(false);
        let cc = *cc;
        match ty.lane_bits() {
            64 => {
                let mut halves = [ones; 2];
                for (h, half) in halves.iter_mut().enumerate() {
                    let (a0, a1) = self.vec_half_words(a, h as u8);
                    let (b0, b1) = self.vec_half_words(b, h as u8);
                    let cond =
                        self.lower_icmp_i64(&cc, ValueRegs::two(a0, a1), ValueRegs::two(b0, b1));
                    let mask = self.csel_reg(cond, ones, zero);
                    *half = self.mov_to_d(mask, mask);
                }
                ValueRegs::two(halves[0], halves[1])
            }
            32 => self.vec_map_words(a, b, |this, x, y| {
                this.cmp_rr(x, y);
                let cond = this.cond_from_intcc(&cc);
                this.csel_reg(cond, ones, zero)
            }),
            bits => self.vec_map_words(a, b, |this, x, y| {
                use IntCC::*;
                // (signed, swap operands, true when GE set)
                let (signed, swap, when_ge) = match cc {
                    Equal | NotEqual => {
                        let diff = this.alu_rrr_raw(ALUOp::Eor, x, y);
                        this.par_alu(Self::par_sub_op(bits, false), zero, diff);
                        return if cc == Equal {
                            this.sel(ones, zero)
                        } else {
                            this.sel(zero, ones)
                        };
                    }
                    UnsignedGreaterThanOrEqual => (false, false, true),
                    UnsignedLessThan => (false, false, false),
                    UnsignedLessThanOrEqual => (false, true, true),
                    UnsignedGreaterThan => (false, true, false),
                    SignedGreaterThanOrEqual => (true, false, true),
                    SignedLessThan => (true, false, false),
                    SignedLessThanOrEqual => (true, true, true),
                    SignedGreaterThan => (true, true, false),
                };
                let (l, r) = if swap { (y, x) } else { (x, y) };
                this.par_alu(Self::par_sub_op(bits, signed), l, r);
                if when_ge {
                    this.sel(ones, zero)
                } else {
                    this.sel(zero, ones)
                }
            }),
        }
    }

    /// `bnot`: `mvn` of each word.
    fn vec_bnot(&mut self, v: ValueRegs) -> ValueRegs {
        let mut halves = [v.regs()[0]; 2];
        for (h, half) in halves.iter_mut().enumerate() {
            let (lo, hi) = self.vec_half_words(v, h as u8);
            let lo = self.mvn(lo);
            let hi = self.mvn(hi);
            *half = self.mov_to_d(lo, hi);
        }
        ValueRegs::two(halves[0], halves[1])
    }

    /// `bitselect`: bits of `x` where `c` is set, else of `y`, as
    /// `y ^ ((x ^ y) & c)` per word.
    fn vec_bitselect(&mut self, c: ValueRegs, x: ValueRegs, y: ValueRegs) -> ValueRegs {
        let mut halves = [c.regs()[0]; 2];
        for (h, half) in halves.iter_mut().enumerate() {
            let cw = self.vec_half_words(c, h as u8);
            let xw = self.vec_half_words(x, h as u8);
            let yw = self.vec_half_words(y, h as u8);
            let word = |this: &mut Self, c: Reg, x: Reg, y: Reg| {
                let d = this.alu_rrr_raw(ALUOp::Eor, x, y);
                let d = this.alu_rrr_raw(ALUOp::And, d, c);
                this.alu_rrr_raw(ALUOp::Eor, y, d)
            };
            let lo = word(self, cw.0, xw.0, yw.0);
            let hi = word(self, cw.1, xw.1, yw.1);
            *half = self.mov_to_d(lo, hi);
        }
        ValueRegs::two(halves[0], halves[1])
    }

    /// `vhigh_bits` (Wasm's `bitmask`): bit `i` of the result is the top bit
    /// of lane `i`. Per word, the lanes' top bits are masked and gathered
    /// into the top of the word by one multiply (for bytes, by `0x00204081`:
    /// bit 7 to 28, 15 to 29, 23 to 30, 31 stays; the other partial
    /// products land at distinct lower bits or overflow, so no carry reaches
    /// the top), then shifted down and inserted with `bfi`.
    fn vec_high_bits(&mut self, ty: Type, v: ValueRegs) -> Reg {
        let bits = ty.lane_bits();
        let lanes_per_word = (32 / bits.min(32)) as u8;
        let words = [self.vec_half_words(v, 0), self.vec_half_words(v, 1)];
        let words = [words[0].0, words[0].1, words[1].0, words[1].1];
        let gather = match bits {
            8 => Some((0x8080_8080u32, 0x0020_4081u32)),
            16 => Some((0x8000_8000, 0x0000_8001)),
            _ => None,
        };
        let consts = gather.map(|(mask, magic)| (self.gen_u32(mask), self.gen_u32(magic)));
        let mut acc: Option<Reg> = None;
        let mut pos = 0u8;
        let word_indices: &[usize] = if bits == 64 { &[1, 3] } else { &[0, 1, 2, 3] };
        for &w in word_indices {
            let word = words[w];
            let chunk = match consts {
                Some((mask, magic)) => {
                    let t = self.alu_rrr_raw(ALUOp::And, word, mask);
                    let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
                    self.lower_ctx.emit(MInst::Mul {
                        rd,
                        rn: t,
                        rm: magic,
                    });
                    self.shift_raw(ShiftOp::Lsr, rd.to_reg(), 32 - lanes_per_word)
                }
                None => self.shift_raw(ShiftOp::Lsr, word, 31),
            };
            let n = if bits == 64 { 1 } else { lanes_per_word };
            acc = Some(match acc {
                None => chunk,
                Some(acc) => {
                    let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
                    self.lower_ctx.emit(MInst::Bfi {
                        rd,
                        ri: acc,
                        rn: chunk,
                        lsb: pos,
                        width: n,
                    });
                    rd.to_reg()
                }
            });
            pos += n;
        }
        acc.unwrap()
    }

    /// `vany_true`: 1 if any bit of the vector is set, else 0.
    fn vec_any_true(&mut self, v: ValueRegs) -> Reg {
        let (a0, a1) = self.vec_half_words(v, 0);
        let (a2, a3) = self.vec_half_words(v, 1);
        let x = self.alu_rrr_raw(ALUOp::Orr, a0, a1);
        let y = self.alu_rrr_raw(ALUOp::Orr, a2, a3);
        let z = self.alu_rrr_raw(ALUOp::Orr, x, y);
        self.lower_ctx.emit(MInst::CmpRImm {
            op: CmpOp::Cmp,
            rn: z,
            imm: 0,
        });
        self.cset(Cond::Ne)
    }

    /// `vall_true`: 1 if every lane is non-zero, else 0. Each word becomes a
    /// mask with all-ones lanes where the lane is non-zero (8/16-bit lanes:
    /// adding all-ones carries, i.e. sets GE, exactly out of the non-zero
    /// lanes; 32/64-bit lanes: a compare), the masks are and-ed, and the
    /// result is whether that is all-ones.
    fn vec_all_true(&mut self, ty: Type, v: ValueRegs) -> Reg {
        let ones = self.gpr_const(true);
        let zero = self.gpr_const(false);
        let words = [self.vec_half_words(v, 0), self.vec_half_words(v, 1)];
        let mut masks = alloc::vec::Vec::new();
        for (lo, hi) in words {
            match ty.lane_bits() {
                64 => {
                    let x = self.alu_rrr_raw(ALUOp::Orr, lo, hi);
                    self.lower_ctx.emit(MInst::CmpRImm {
                        op: CmpOp::Cmp,
                        rn: x,
                        imm: 0,
                    });
                    masks.push(self.csel_reg(Cond::Ne, ones, zero));
                }
                32 => {
                    for w in [lo, hi] {
                        self.lower_ctx.emit(MInst::CmpRImm {
                            op: CmpOp::Cmp,
                            rn: w,
                            imm: 0,
                        });
                        masks.push(self.csel_reg(Cond::Ne, ones, zero));
                    }
                }
                bits => {
                    let op = if bits == 8 {
                        ParAluOp::Uadd8
                    } else {
                        ParAluOp::Uadd16
                    };
                    for w in [lo, hi] {
                        self.par_alu(op, w, ones);
                        masks.push(self.sel(ones, zero));
                    }
                }
            }
        }
        let mut acc = masks[0];
        for &m in &masks[1..] {
            acc = self.alu_rrr_raw(ALUOp::And, acc, m);
        }
        self.cmp_rr(acc, ones);
        self.cset(Cond::Eq)
    }

    /// `smin`/`smax`/`umin`/`umax` on 8/16/32-bit lanes: a parallel
    /// subtract and `sel`, or `cmp` and a conditional select per word.
    fn vec_minmax(
        &mut self,
        ty: Type,
        signed: bool,
        max: bool,
        a: ValueRegs,
        b: ValueRegs,
    ) -> ValueRegs {
        let bits = ty.lane_bits();
        if bits == 64 {
            // The 64-bit compare and a conditional select of both words, per half.
            let cc = match (signed, max) {
                (true, true) => IntCC::SignedGreaterThan,
                (true, false) => IntCC::SignedLessThan,
                (false, true) => IntCC::UnsignedGreaterThan,
                (false, false) => IntCC::UnsignedLessThan,
            };
            let mut halves = [a.regs()[0]; 2];
            for (h, half) in halves.iter_mut().enumerate() {
                let (a0, a1) = self.vec_half_words(a, h as u8);
                let (b0, b1) = self.vec_half_words(b, h as u8);
                let cond = self.lower_icmp_i64(&cc, ValueRegs::two(a0, a1), ValueRegs::two(b0, b1));
                let lo = self.csel_reg(cond, a0, b0);
                let hi = self.csel_reg(cond, a1, b1);
                *half = self.mov_to_d(lo, hi);
            }
            return ValueRegs::two(halves[0], halves[1]);
        }
        self.vec_map_words(a, b, |this, x, y| {
            if bits == 32 {
                this.cmp_rr(x, y);
                let cond = match (signed, max) {
                    (true, true) => Cond::Gt,
                    (true, false) => Cond::Lt,
                    (false, true) => Cond::Hi,
                    (false, false) => Cond::Lo,
                };
                this.csel_reg(cond, x, y)
            } else {
                // GE set where x >= y.
                this.par_alu(Self::par_sub_op(bits, signed), x, y);
                if max { this.sel(x, y) } else { this.sel(y, x) }
            }
        })
    }

    /// Whether the ARMv6 SIMD / DSP instructions may be used.
    fn use_dsp(&mut self) -> bool {
        self.backend.has_dsp()
    }

    /// Bits `32*index .. 32*index+31` of a 128-bit constant.
    fn u128_word(&mut self, val: u128, index: u8) -> u64 {
        u64::from((val >> (32 * u32::from(index))) as u32)
    }

    fn offset32_plus(&mut self, offset: Offset32, add: i32) -> i32 {
        i32::from(offset) + add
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

    /// Map a `FloatCC` to the ARM condition testing the flags left by a `vcmp`
    /// (`vmrs`). The `vcmp` sets N/Z/C/V per an IEEE ordered comparison, with an
    /// unordered result giving C=1, V=1.
    fn cond_from_floatcc(&mut self, cc: &FloatCC) -> Cond {
        match cc {
            FloatCC::Equal => Cond::Eq,
            FloatCC::NotEqual => Cond::Ne,
            FloatCC::LessThan => Cond::Mi,
            FloatCC::LessThanOrEqual => Cond::Ls,
            FloatCC::GreaterThan => Cond::Gt,
            FloatCC::GreaterThanOrEqual => Cond::Ge,
            FloatCC::Ordered => Cond::Vc,
            FloatCC::Unordered => Cond::Vs,
            FloatCC::UnorderedOrLessThan => Cond::Lt,
            FloatCC::UnorderedOrLessThanOrEqual => Cond::Le,
            FloatCC::UnorderedOrGreaterThan => Cond::Hi,
            FloatCC::UnorderedOrGreaterThanOrEqual => Cond::Hs,
            // These need a two-condition sequence and are handled by dedicated
            // lowering rules (`gen_fcmp_one` / `gen_fcmp_ueq`) before reaching
            // this single-condition mapping.
            FloatCC::OrderedNotEqual | FloatCC::UnorderedOrEqual => {
                unreachable!("arm32: fcmp {cc:?} is lowered via a two-condition sequence")
            }
        }
    }

    /// `fcopysign` for f32: clear the sign bit of `a` and OR in `b`'s sign,
    /// working on the raw bits in GPRs.
    fn gen_copysign_f32(&mut self, a: Reg, b: Reg) -> Reg {
        let sign_mask = 0x8000_0000;
        let a_bits = self.mov_from_s_raw(a);
        let b_bits = self.mov_from_s_raw(b);
        let sign = self.alu_imm_raw(ALUOp::And, b_bits, sign_mask);
        let cleared = self.alu_imm_raw(ALUOp::Bic, a_bits, sign_mask);
        let res = self.alu_raw(ALUOp::Orr, false, cleared, sign);
        self.mov_to_s_raw(res)
    }

    /// `fcopysign` for f64: the sign bit lives in the high word.
    fn gen_fneg_f64(&mut self, a: Reg) -> Reg {
        let (lo, hi) = self.mov_from_d_raw(a);
        let hi = self.alu_imm_raw(ALUOp::Eor, hi, 0x8000_0000);
        self.mov_to_d_raw(lo, hi)
    }

    fn gen_fabs_f64(&mut self, a: Reg) -> Reg {
        let (lo, hi) = self.mov_from_d_raw(a);
        let hi = self.alu_imm_raw(ALUOp::Bic, hi, 0x8000_0000);
        self.mov_to_d_raw(lo, hi)
    }

    fn gen_copysign_f64(&mut self, a: Reg, b: Reg) -> Reg {
        let sign_mask = 0x8000_0000;
        let (a_lo, a_hi) = self.mov_from_d_raw(a);
        let (_b_lo, b_hi) = self.mov_from_d_raw(b);
        let sign = self.alu_imm_raw(ALUOp::And, b_hi, sign_mask);
        let cleared = self.alu_imm_raw(ALUOp::Bic, a_hi, sign_mask);
        let res_hi = self.alu_raw(ALUOp::Orr, false, cleared, sign);
        self.mov_to_d_raw(a_lo, res_hi)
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

    fn gen_fcvt_to_int(
        &mut self,
        dst: Type,
        signed: bool,
        sat: bool,
        src: Type,
        x: Reg,
    ) -> ValueRegs {
        self.lower_fcvt_to_int(dst, signed, sat, src, x)
    }

    fn gen_fcvt_from_int64(&mut self, dst: Type, signed: bool, x: ValueRegs) -> Reg {
        self.lower_fcvt_from_int64(dst, signed, x)
    }

    /// `udiv` with a divide-by-zero trap check.
    fn gen_udiv(&mut self, x: Reg, y: Reg) -> Reg {
        self.emit_divz_check(y);
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::UDiv { rd, rn: x, rm: y });
        rd.to_reg()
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
