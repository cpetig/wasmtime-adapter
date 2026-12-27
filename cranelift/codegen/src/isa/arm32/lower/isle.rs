//! ISLE integration glue code for arm32 lowering.

// Pull in the ISLE generated code.
pub mod generated_code;
use generated_code::{MInst, NeonInst};

// Types that the generated ISLE code refers to via `use super::*`.
use crate::ir::condcodes::{FloatCC, IntCC};
use crate::ir::immediates::*;
use crate::ir::types::*;
use crate::ir::{
    BlockCall, ExternalName, Inst, InstructionData, LibCall, MemFlags, Opcode, TrapCode, Value,
    ValueList,
};
use crate::isa::CallConv;
use crate::isa::arm32::Arm32Backend;
use crate::isa::arm32::abi::Arm32MachineDeps;
use crate::isa::arm32::inst::{
    ALUOp, AMode, BfxOp, BitOp, CmpOp, Cond, DspMul3Op, ExtAddOp, ExtOp, FpuOp2, FpuOp3, FpuSize,
    LoadKind, ParAluOp, PkhOp, QAluOp, ReturnCallInfo, SatOp, ShiftOp, StoreKind, VfpSig,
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
use cranelift_assembler_arm32::neon::{
    Neon2Op, Neon3Op, NeonNarrowOp, NeonPermuteOp, NeonShiftOp, NeonSize, NeonVmovImm,
};
use regalloc2::PReg;
use smallvec::SmallVec;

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
    /// Emit a NEON instruction that has a new D register as its result.
    fn neon_raw(&mut self, inst: impl FnOnce(Writable<Reg>) -> NeonInst) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Neon { inst: inst(rd) });
        rd.to_reg()
    }

    /// `vtbl` with a table of one to four registers.
    fn neon_vtbl(&mut self, table: &[Reg], rm: Reg) -> Reg {
        let entry = |i: usize| *table.get(i).unwrap_or(&table[0]);
        self.neon_raw(|rd| NeonInst::Vtbl {
            len: table.len() as u8,
            rd,
            rn0: entry(0),
            rn1: entry(1),
            rn2: entry(2),
            rn3: entry(3),
            rm,
        })
    }

    /// `shuffle` with NEON.
    fn neon_shuffle_halves(&mut self, sources: &[Reg; 4], mask: u128) -> ValueRegs {
        // Both halves of the result often need the same instruction or constant.
        let mut permuted = None;
        let mut index_reg = None;
        let mut half = |mask: u64| {
            // The register and the number of each byte.
            let bytes = mask
                .to_le_bytes()
                .map(|b| (sources[usize::from(b / 8)], b % 8));
            let first = bytes[0];
            let selects =
                |byte: &dyn Fn(u8) -> (Reg, u8)| (0..8).zip(bytes).all(|(i, b)| byte(i) == b);

            // Consecutive bytes of one or two registers.
            let (rn, amount) = first;
            let rm = bytes[7].0;
            let consecutive = |i| {
                let byte = amount + i;
                (if byte < 8 { rn } else { rm }, byte % 8)
            };
            if selects(&consecutive) {
                if amount == 0 {
                    return rn;
                }
                return self.neon_raw(|rd| NeonInst::Vext { rd, rn, rm, amount });
            }

            for (size, len) in [(NeonSize::S32, 4), (NeonSize::S16, 2), (NeonSize::S8, 1)] {
                // The same lane everywhere.
                let (rm, byte) = first;
                if byte % len == 0 && selects(&|i| (rm, byte + i % len)) {
                    let lane = byte / len;
                    return self.neon_raw(|rd| NeonInst::VdupLane { size, rd, rm, lane });
                }
                // The lanes in reverse order.
                if selects(&|i| (rm, 8 - len - i / len * len + i % len)) {
                    let op = Neon2Op::Vrev64;
                    return self.neon_raw(|rd| NeonInst::Rr { op, size, rd, rm });
                }
                // The first or the second result of a permutation of two registers.
                for op in [
                    NeonPermuteOp::Vtrn,
                    NeonPermuteOp::Vuzp,
                    NeonPermuteOp::Vzip,
                ] {
                    if size == NeonSize::S32 && op != NeonPermuteOp::Vtrn {
                        continue;
                    }
                    let lanes = 8 / len;
                    for result in 0..2 {
                        // Lane `i` of the result is this lane of `rn` or `rm`.
                        let lane = |i: u8| match op {
                            NeonPermuteOp::Vtrn => (i % 2, i - i % 2 + result),
                            NeonPermuteOp::Vuzp => (2 * i / lanes, 2 * i % lanes + result),
                            NeonPermuteOp::Vzip => (i % 2, (i + result * lanes) / 2),
                        };
                        let source = |register| {
                            let i = (0..lanes).find(|&i| lane(i).0 == register).unwrap();
                            bytes[usize::from(i * len)].0
                        };
                        let (rn, rm) = (source(0), source(1));
                        let permutation = |i| {
                            let (register, lane) = lane(i / len);
                            (if register == 0 { rn } else { rm }, lane * len + i % len)
                        };
                        if !selects(&permutation) {
                            continue;
                        }
                        let key = (op, size, rn, rm);
                        let results = match permuted {
                            Some((other, results)) if other == key => results,
                            _ => {
                                let rd_m = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
                                let rd_n = self.neon_raw(|rd_n| NeonInst::Permute {
                                    op,
                                    size,
                                    rd_n,
                                    rd_m,
                                    rn,
                                    rm,
                                });
                                [rd_n, rd_m.to_reg()]
                            }
                        };
                        permuted = Some((key, results));
                        return results[usize::from(result)];
                    }
                }
            }

            // All others look up each byte in a table of the registers that are needed.
            let mut table: SmallVec<[Reg; 4]> = SmallVec::new();
            let indices = bytes.map(|(reg, byte)| {
                let entry = table.iter().position(|&other| other == reg);
                let entry = entry.unwrap_or_else(|| {
                    table.push(reg);
                    table.len() - 1
                });
                entry as u8 * 8 + byte
            });
            let indices = u64::from_le_bytes(indices);
            let rm = match index_reg {
                Some((other, reg)) if other == indices => reg,
                _ => self.neon_const(indices),
            };
            index_reg = Some((indices, rm));
            self.neon_vtbl(&table, rm)
        };
        let lo = half(mask as u64);
        let hi = half((mask >> 64) as u64);
        ValueRegs::two(lo, hi)
    }

    /// Any constant in a D register.
    fn neon_const(&mut self, value: u64) -> Reg {
        if NeonVmovImm::is_encodable(value) {
            return self.neon_raw(|rd| NeonInst::Imm { rd, value });
        }
        let rt_lo = self.gen_u32(value as u32);
        let rt_hi = self.gen_u32((value >> 32) as u32);
        let rd = self.lower_ctx.alloc_tmp(F64).only_reg().unwrap();
        self.lower_ctx.emit(MInst::MovToFpu64 { rd, rt_lo, rt_hi });
        rd.to_reg()
    }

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

    /// The four 32-bit words of a vector, least significant first.
    fn vec_words(&mut self, v: ValueRegs) -> [Reg; 4] {
        let (w0, w1) = self.vec_half_words(v, 0);
        let (w2, w3) = self.vec_half_words(v, 1);
        [w0, w1, w2, w3]
    }

    /// A vector from its four 32-bit words, least significant first.
    fn vec_from_words(&mut self, w: [Reg; 4]) -> ValueRegs {
        let lo = self.mov_to_d(w[0], w[1]);
        let hi = self.mov_to_d(w[2], w[3]);
        ValueRegs::two(lo, hi)
    }

    /// Apply `f` to each word of a vector.
    fn vec_map_words1(
        &mut self,
        v: ValueRegs,
        mut f: impl FnMut(&mut Self, Reg) -> Reg,
    ) -> ValueRegs {
        let w = self.vec_words(v);
        let out = w.map(|w| f(self, w));
        self.vec_from_words(out)
    }

    fn ext_raw(&mut self, op: ExtOp, rm: Reg) -> Reg {
        self.ext_ror_raw(op, rm, 0)
    }

    /// `op rd, rm, ror #rotation`: the extension of `rm` rotated right.
    fn ext_ror_raw(&mut self, op: ExtOp, rm: Reg, rotation: u8) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ExtRR {
            op,
            rd,
            rm,
            rotation,
        });
        rd.to_reg()
    }

    /// `op rd, rn, rm`: `rn` plus the extension of `rm`.
    fn ext_add_raw(&mut self, op: ExtAddOp, rn: Reg, rm: Reg) -> Reg {
        self.ext_add_ror_raw(op, rn, rm, 0)
    }

    /// `op rd, rn, rm, ror #rotation`: `rn` plus the extension of `rm`
    /// rotated right.
    fn ext_add_ror_raw(&mut self, op: ExtAddOp, rn: Reg, rm: Reg, rotation: u8) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ExtAdd {
            op,
            rd,
            rn,
            rm,
            rotation,
        });
        rd.to_reg()
    }

    fn dsp_mul_raw(&mut self, op: DspMul3Op, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::DspMul3 { op, rd, rn, rm });
        rd.to_reg()
    }

    /// `op{s} rd, rn, rm`, which sets the NZCV flags.
    fn alu_flags_raw(&mut self, op: ALUOp, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::AluRRRFlags { op, rd, rn, rm });
        rd.to_reg()
    }

    /// The full product of two 32-bit integers.
    fn mul_long_raw(&mut self, signed: bool, rn: Reg, rm: Reg) -> (Reg, Reg) {
        let rd_lo = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        let rd_hi = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(if signed {
            MInst::Smull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            }
        } else {
            MInst::Umull {
                rd_lo,
                rd_hi,
                rn,
                rm,
            }
        });
        (rd_lo.to_reg(), rd_hi.to_reg())
    }

    /// Apply `f` to each pair of corresponding 64-bit halves of two vectors,
    /// each as two words.
    fn vec_map_halves(
        &mut self,
        a: ValueRegs,
        b: ValueRegs,
        mut f: impl FnMut(&mut Self, [Reg; 2], [Reg; 2]) -> [Reg; 2],
    ) -> ValueRegs {
        let mut words = [a.regs()[0]; 4];
        for (h, words) in words.chunks_mut(2).enumerate() {
            let (a0, a1) = self.vec_half_words(a, h as u8);
            let (b0, b1) = self.vec_half_words(b, h as u8);
            words.copy_from_slice(&f(self, [a0, a1], [b0, b1]));
        }
        self.vec_from_words(words)
    }

    /// A saturating add or subtract of integers of `N` words, least significant
    /// word first.
    fn sat_add_sub_words<const N: usize>(
        &mut self,
        signed: bool,
        sub: bool,
        x: [Reg; N],
        y: [Reg; N],
    ) -> [Reg; N] {
        // The result in case of an overflow. For signed integers that depends on
        // the sign of `x`.
        let mut limit = if signed {
            let sign = self.shift_raw(ShiftOp::Asr, x[N - 1], 31);
            let mut limit = [self.mvn(sign); N];
            let max = self.gen_u32(0x7fff_ffff);
            limit[N - 1] = self.alu_rrr_raw(ALUOp::Eor, sign, max);
            limit
        } else {
            [self.gpr_const(!sub); N]
        };
        let (op, op_carry) = if sub {
            (ALUOp::Sub, ALUOp::Sbc)
        } else {
            (ALUOp::Add, ALUOp::Adc)
        };
        let mut result = x;
        for i in 0..N {
            let op = if i == 0 { op } else { op_carry };
            result[i] = self.alu_flags_raw(op, x[i], y[i]);
        }
        let overflow = match (signed, sub) {
            (true, _) => Cond::Vs,
            (false, false) => Cond::Hs,
            (false, true) => Cond::Lo,
        };
        for (limit, result) in limit.iter_mut().zip(result) {
            *limit = self.csel_reg(overflow, *limit, result);
        }
        limit
    }

    /// Multiply the 16-bit lanes of a word.
    fn mul_word_16(&mut self, x: Reg, y: Reg) -> Reg {
        let lo = self.mul_raw(x, y);
        let hi = self.dsp_mul_raw(DspMul3Op::Smultt, x, y);
        self.pack_lo_halves(lo, hi)
    }

    fn mul_raw(&mut self, rn: Reg, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Mul { rd, rn, rm });
        rd.to_reg()
    }

    /// `pkhbt rd, lo, hi`: the low halfword of `lo` and the high one of `hi`.
    fn pkhbt_raw(&mut self, lo: Reg, hi: Reg) -> Reg {
        self.pkh_raw(PkhOp::Pkhbt, lo, hi, 0)
    }

    /// `pkhbt rd, rn, rm, lsl #shift` (the low halfword of `rn`, the high
    /// one of the shifted `rm`) or `pkhtb rd, rn, rm, asr #shift` (the high
    /// halfword of `rn`, the low one of the shifted `rm`).
    fn pkh_raw(&mut self, op: PkhOp, rn: Reg, rm: Reg, shift: u8) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Pkh {
            op,
            rd,
            rn,
            rm,
            shift,
        });
        rd.to_reg()
    }

    /// `lo`'s low halfword and `hi`'s low halfword (as the high one).
    fn pack_lo_halves(&mut self, lo: Reg, hi: Reg) -> Reg {
        self.pkh_raw(PkhOp::Pkhbt, lo, hi, 16)
    }

    fn sat_raw(&mut self, op: SatOp, sat_bits: u8, rm: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::Sat {
            op,
            rd,
            sat_bits,
            rm,
        });
        rd.to_reg()
    }

    /// `op rd, rm, rn` (`qdadd`: `sat(rm + sat(2 * rn))`).
    fn qalu_raw(&mut self, op: QAluOp, rm: Reg, rn: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::QAlu { op, rd, rm, rn });
        rd.to_reg()
    }

    fn shift_by_reg_raw(&mut self, op: ShiftOp, rm: Reg, rs: Reg) -> Reg {
        let rd = self.lower_ctx.alloc_tmp(I32).only_reg().unwrap();
        self.lower_ctx.emit(MInst::ShiftReg { op, rd, rm, rs });
        rd.to_reg()
    }

    /// A shift by a constant amount, where 0 is no shift.
    fn shift_imm_or_copy(&mut self, op: ShiftOp, rm: Reg, amount: u8) -> Reg {
        if amount == 0 {
            rm
        } else {
            self.shift_raw(op, rm, amount)
        }
    }

    /// Widen the lanes of one word of `bits`-bit lanes to two words of
    /// lanes twice as wide.
    fn widen_word(&mut self, bits: u32, signed: bool, w: Reg) -> (Reg, Reg) {
        match bits {
            8 => {
                // Even bytes, then odd bytes, as halfwords.
                let op = if signed { ExtOp::Sxtb16 } else { ExtOp::Uxtb16 };
                let even = self.ext_raw(op, w);
                let odd = self.ext_ror_raw(op, w, 8);
                // Bytes 0, 1, then bytes 2, 3.
                let lo = self.pack_lo_halves(even, odd);
                let hi = self.pkh_raw(PkhOp::Pkhtb, odd, even, 16);
                (lo, hi)
            }
            16 => {
                if signed {
                    (
                        self.ext_raw(ExtOp::Sxth, w),
                        self.shift_raw(ShiftOp::Asr, w, 16),
                    )
                } else {
                    (
                        self.ext_raw(ExtOp::Uxth, w),
                        self.shift_raw(ShiftOp::Lsr, w, 16),
                    )
                }
            }
            32 => {
                let hi = if signed {
                    self.shift_raw(ShiftOp::Asr, w, 31)
                } else {
                    self.gpr_const(false)
                };
                (w, hi)
            }
            _ => unreachable!(),
        }
    }

    /// Words `w0`, `w1` (64 bits of `ty`'s half-width lanes), widened to
    /// `ty`.
    fn widen_words(&mut self, ty: Type, signed: bool, w0: Reg, w1: Reg) -> ValueRegs {
        let bits = ty.lane_bits() / 2;
        let (a, b) = self.widen_word(bits, signed, w0);
        let (c, d) = self.widen_word(bits, signed, w1);
        self.vec_from_words([a, b, c, d])
    }

    /// The low bytes of the 16-bit lanes of two words, packed into one
    /// word, after saturating them to 8 bits if `op` (`ssat16` or `usat16`)
    /// is given.
    fn narrow_word_16(&mut self, op: Option<SatOp>, w0: Reg, w1: Reg, spread: Reg) -> Reg {
        let (s0, s1) = match op {
            Some(op) => (self.sat_raw(op, 8, w0), self.sat_raw(op, 8, w1)),
            None => (w0, w1),
        };
        // Lanes at bytes 0 and 2 of each.
        let u0 = self.ext_raw(ExtOp::Uxtb16, s0);
        let u1 = self.ext_raw(ExtOp::Uxtb16, s1);
        // Bytes 0, 1 of `lo` are lanes 0, 1.
        let t = self.shift_raw(ShiftOp::Lsr, u0, 8);
        let lo = self.alu_rrr_raw(ALUOp::Orr, u0, t);
        // `u1 * 0x10100` (`u1 << 8 | u1 << 16`, no carries): bytes 2, 3 are
        // lanes 2, 3.
        let hi = self.mul_raw(u1, spread);
        self.pkhbt_raw(lo, hi)
    }

    /// Per word, the masks and bias of a shift of `bits`-bit lanes by `n`:
    /// the bits of each lane that stay, and for `sshr` the sign bit of a
    /// lane shifted by `n`. `n` is either constant or in a register, already
    /// reduced modulo `bits`.
    fn lane_shift_consts(&mut self, op: ShiftOp, bits: u32, n: Result<u8, Reg>) -> (Reg, Reg) {
        let lane: u32 = (1 << bits) - 1;
        let rep: u32 = if bits == 8 { 0x0101_0101 } else { 0x0001_0001 };
        let sign = 1u32 << (bits - 1);
        match n {
            Ok(n) => {
                let keep = match op {
                    ShiftOp::Lsl => (lane << n) & lane,
                    _ => lane >> n,
                };
                let keep = self.gen_u32(keep * rep);
                let bias = self.gen_u32((sign >> n) * rep);
                (keep, bias)
            }
            Err(n) => {
                let rep = self.gen_u32(rep);
                let lane_r = self.gen_u32(lane);
                let keep = match op {
                    ShiftOp::Lsl => {
                        let k = self.shift_by_reg_raw(ShiftOp::Lsl, lane_r, n);
                        let ext = if bits == 8 { ExtOp::Uxtb } else { ExtOp::Uxth };
                        self.ext_raw(ext, k)
                    }
                    _ => self.shift_by_reg_raw(ShiftOp::Lsr, lane_r, n),
                };
                let keep = self.mul_raw(keep, rep);
                let bias = if op == ShiftOp::Asr {
                    let s = self.gen_u32(sign);
                    let b = self.shift_by_reg_raw(ShiftOp::Lsr, s, n);
                    self.mul_raw(b, rep)
                } else {
                    keep
                };
                (keep, bias)
            }
        }
    }

    /// A shift of each word, by a constant or a register amount.
    fn word_shift(&mut self, op: ShiftOp, w: Reg, n: Result<u8, Reg>) -> Reg {
        match n {
            Ok(n) => self.shift_imm_or_copy(op, w, n),
            Err(n) => self.shift_by_reg_raw(op, w, n),
        }
    }

    /// `ishl`/`ushr`/`sshr` of 8/16/32-bit lanes by `n` (reduced modulo the
    /// lane width). 8/16-bit lanes: the shift of the whole word, with the
    /// bits that crossed into a neighbouring lane masked off; `sshr` shifts
    /// `x ^ sign` logically and subtracts `sign >> n` per lane, which
    /// extends the sign.
    fn vec_shift_lanes(
        &mut self,
        op: ShiftOp,
        ty: Type,
        x: ValueRegs,
        n: Result<u8, Reg>,
    ) -> ValueRegs {
        let bits = ty.lane_bits();
        if n == Ok(0) {
            return x;
        }
        if bits == 32 {
            return self.vec_map_words1(x, |this, w| this.word_shift(op, w, n));
        }
        let (keep, bias) = self.lane_shift_consts(op, bits, n);
        let signs = if op == ShiftOp::Asr {
            let rep: u32 = if bits == 8 { 0x8080_8080 } else { 0x8000_8000 };
            Some(self.gen_u32(rep))
        } else {
            None
        };
        let sub = if bits == 8 {
            ParAluOp::Usub8
        } else {
            ParAluOp::Usub16
        };
        self.vec_map_words1(x, |this, w| match signs {
            None => {
                let s = this.word_shift(op, w, n);
                this.alu_rrr_raw(ALUOp::And, s, keep)
            }
            Some(signs) => {
                let f = this.alu_rrr_raw(ALUOp::Eor, w, signs);
                let s = this.word_shift(ShiftOp::Lsr, f, n);
                let s = this.alu_rrr_raw(ALUOp::And, s, keep);
                this.par_alu(sub, s, bias)
            }
        })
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
        self.lower_ctx.emit(MInst::ExtRR {
            op,
            rd,
            rm: r,
            rotation: 0,
        });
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

impl Arm32IsleContext<'_, '_, MInst, Arm32Backend> {
    /// Call a library function that takes and returns values in single
    /// registers.
    fn emit_libcall(&mut self, libcall: LibCall, args: &[Reg]) -> Reg {
        use generated_code::Context as _;

        let flags = &self.backend.flags;
        let call_conv =
            CallConv::for_libcall(flags, CallConv::triple_default(&self.backend.triple));
        let signature = libcall.signature(call_conv, I32);
        let vfp = VfpSig::new(&signature);
        let outputs = self.lower_ctx.gen_call_output(&signature);
        if !self.lower_ctx.sigs().have_abi_sig_for_signature(&signature) {
            self.lower_ctx
                .sigs_mut()
                .make_abi_sig_from_ir_signature::<Arm32MachineDeps>(signature.clone(), flags)
                .expect("the signatures of library calls are supported");
        }
        let sig = self.lower_ctx.sigs().abi_sig_for_signature(&signature);

        let args: SmallVec<[ValueRegs; 4]> = args.iter().map(|&arg| ValueRegs::one(arg)).collect();
        let uses = self.lower_ctx.gen_call_args(sig, &args);
        let defs = self.lower_ctx.gen_call_rets(sig, &outputs);
        let name = ExternalName::LibCall(libcall);
        if flags.use_colocated_libcalls() {
            let info = self.gen_call_info(sig, name, uses, defs, None, false);
            self.lower_ctx.emit(MInst::Call { info, vfp });
        } else {
            let target = generated_code::constructor_load_ext_name(self, name, 0);
            let info = self.gen_call_ind_info(sig, target, uses, defs, None);
            self.lower_ctx.emit(MInst::CallInd { info, vfp });
        }
        outputs[0].only_reg().unwrap()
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

    fn is_pic(&mut self) -> bool {
        self.backend.flags.is_pic()
    }

    fn vfp_sig(&mut self, sig_ref: SigRef) -> VfpSig {
        VfpSig::new(&self.lower_ctx.dfg().signatures[sig_ref])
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

    /// The address `offset` bytes after `slot_offset` in a stack slot.
    fn stack_slot_amode(
        &mut self,
        slot: StackSlot,
        slot_offset: Offset32,
        offset: i32,
    ) -> Option<AMode> {
        let base = self.lower_ctx.abi().sized_stackslot_offsets()[slot];
        let offset = i64::from(base) + i64::from(slot_offset) + i64::from(offset);
        // The offset from `sp` also includes the outgoing arguments, whose size
        // is not known yet. If they push it out of range, the instruction is
        // still correct but needs a scratch register.
        (0..4096)
            .contains(&offset)
            .then_some(AMode::SlotOffset { offset })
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

    fn ty_wide_int(&mut self, ty: Type) -> Option<Type> {
        matches!(ty, I64 | I128).then_some(ty)
    }

    fn libcall_1(&mut self, libcall: &LibCall, x: Reg) -> Reg {
        self.emit_libcall(*libcall, &[x])
    }

    fn libcall_3(&mut self, libcall: &LibCall, x: Reg, y: Reg, z: Reg) -> Reg {
        self.emit_libcall(*libcall, &[x, y, z])
    }

    fn i128_from_halves(&mut self, lo: ValueRegs, hi: ValueRegs) -> ValueRegs {
        let (lo, hi) = (lo.regs(), hi.regs());
        ValueRegs::from_slice(&[lo[0], lo[1], hi[0], hi[1]])
    }

    /// Shift/rotate a 128-bit value by a constant amount: move whole words, then
    /// combine each word with the neighbor that its missing bits come from.
    fn gen_i128_shift_imm(&mut self, op: &ShiftOp, x: ValueRegs, amount: u64) -> ValueRegs {
        let x = x.regs();
        let words = (amount & 127) as usize / 32;
        let n = (amount & 31) as u8;
        // The word shifted in where there is none left in `x`.
        let fill = match op {
            _ if amount & 127 == 0 => return ValueRegs::from_slice(x),
            ShiftOp::Ror => None,
            ShiftOp::Asr => Some(self.shift_raw(ShiftOp::Asr, x[3], 31)),
            ShiftOp::Lsl | ShiftOp::Lsr => Some(self.gen_constant(0)),
        };
        let mut result = [x[0]; 4];
        for (i, result) in result.iter_mut().enumerate() {
            // The word at index `i` after moving by `words + extra` words, or
            // `None` if it is only made of shifted-in bits.
            let word = |extra: usize| {
                let distance = words + extra;
                match op {
                    ShiftOp::Lsl => i.checked_sub(distance).map(|i| x[i]),
                    ShiftOp::Lsr | ShiftOp::Asr => x.get(i + distance).copied(),
                    ShiftOp::Ror => Some(x[(i + distance) % 4]),
                }
            };
            *result = match (word(0), word(1)) {
                (None, _) => fill.unwrap(),
                (Some(near), _) if n == 0 => near,
                // The outermost word.
                (Some(near), None) => self.shift_raw(*op, near, n),
                (Some(near), Some(far)) => {
                    let (toward, away) = match op {
                        ShiftOp::Lsl => (ShiftOp::Lsl, ShiftOp::Lsr),
                        _ => (ShiftOp::Lsr, ShiftOp::Lsl),
                    };
                    let near = self.shift_raw(toward, near, n);
                    let far = self.shift_raw(away, far, 32 - n);
                    self.orr_raw(near, far)
                }
            };
        }
        ValueRegs::from_slice(&result)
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

    /// Whether the 64-bit exclusive load and store instructions may be used.
    fn use_ldrexd(&mut self) -> bool {
        self.backend.has_ldrexd()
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
    fn use_neon(&mut self) -> bool {
        self.backend.has_neon()
    }

    fn neon_size(&mut self, ty: Type) -> NeonSize {
        match ty.lane_bits() {
            8 => NeonSize::S8,
            16 => NeonSize::S16,
            32 => NeonSize::S32,
            64 => NeonSize::S64,
            bits => unreachable!("lanes of {bits} bits"),
        }
    }

    fn ty_vec128_int_fits_32(&mut self, ty: Type) -> Option<Type> {
        (ty.is_vector() && ty.bits() == 128 && ty.lane_type().is_int() && ty.lane_bits() <= 32)
            .then_some(ty)
    }

    fn neon_imm_half(&mut self, value: u128, half: u8) -> Option<u64> {
        let value = (value >> (64 * u32::from(half))) as u64;
        NeonVmovImm::is_encodable(value).then_some(value)
    }

    fn shift_amount_mask(&mut self, ty: Type) -> u32 {
        ty.lane_bits() - 1
    }

    fn lane_half(&mut self, ty: Type, lane: u8) -> u8 {
        lane / (ty.lane_count() / 2) as u8
    }

    fn lane_in_half(&mut self, ty: Type, lane: u8) -> u8 {
        lane % (ty.lane_count() / 2) as u8
    }

    fn neon_vec_shift_const(
        &mut self,
        op: &NeonShiftOp,
        ty: Type,
        x: ValueRegs,
        n: u64,
    ) -> ValueRegs {
        let amount = (n % u64::from(ty.lane_bits())) as u8;
        if amount == 0 {
            return x;
        }
        let size = self.neon_size(ty);
        let mut half = |rm| {
            self.neon_raw(|rd| NeonInst::ShiftImm {
                op: *op,
                size,
                rd,
                rm,
                amount,
            })
        };
        ValueRegs::two(half(x.regs()[0]), half(x.regs()[1]))
    }

    fn neon_swizzle(&mut self, x: ValueRegs, idx: ValueRegs) -> ValueRegs {
        let table = [x.regs()[0], x.regs()[1]];
        // `vtbl` returns zero for all other indices, too.
        let lo = self.neon_vtbl(&table, idx.regs()[0]);
        let hi = self.neon_vtbl(&table, idx.regs()[1]);
        ValueRegs::two(lo, hi)
    }

    fn neon_shuffle(&mut self, x: ValueRegs, y: ValueRegs, mask: u128) -> ValueRegs {
        let sources = [x.regs()[0], x.regs()[1], y.regs()[0], y.regs()[1]];
        self.neon_shuffle_halves(&sources, mask)
    }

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
                        self.lower_icmp_wide(&cc, ValueRegs::two(a0, a1), ValueRegs::two(b0, b1));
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
                let cond =
                    self.lower_icmp_wide(&cc, ValueRegs::two(a0, a1), ValueRegs::two(b0, b1));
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

    /// `imul` of 8-bit lanes (as two multiplies of 16-bit lanes per word), of
    /// 16-bit lanes (per word: `mul` gives the low lane, `smultt` the high one)
    /// or of 32-bit lanes.
    fn vec_imul(&mut self, ty: Type, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        self.vec_map_words(a, b, |this, x, y| match ty.lane_bits() {
            8 => {
                // The low byte of a 16-bit product only depends on the low bytes.
                let even = this.mul_word_16(x, y);
                let x = this.shift_raw(ShiftOp::Lsr, x, 8);
                let y = this.shift_raw(ShiftOp::Lsr, y, 8);
                let odd = this.mul_word_16(x, y);
                let even = this.ext_raw(ExtOp::Uxtb16, even);
                let odd = this.ext_raw(ExtOp::Uxtb16, odd);
                let odd = this.shift_raw(ShiftOp::Lsl, odd, 8);
                this.alu_rrr_raw(ALUOp::Orr, even, odd)
            }
            16 => this.mul_word_16(x, y),
            _ => this.mul_raw(x, y),
        })
    }

    /// `imul` of the sign-extended low or high halves of two vectors of
    /// 16-bit lanes (`smulbb`/`smultt` per lane), or of 32-bit lanes (`smull`
    /// or `umull` per lane).
    fn vec_extmul(
        &mut self,
        ty: Type,
        signed: bool,
        high: bool,
        a: ValueRegs,
        b: ValueRegs,
    ) -> ValueRegs {
        let (a0, a1) = self.vec_half_words(a, u8::from(high));
        let (b0, b1) = self.vec_half_words(b, u8::from(high));
        if ty.lane_bits() == 32 {
            let w = [
                self.dsp_mul_raw(DspMul3Op::Smulbb, a0, b0),
                self.dsp_mul_raw(DspMul3Op::Smultt, a0, b0),
                self.dsp_mul_raw(DspMul3Op::Smulbb, a1, b1),
                self.dsp_mul_raw(DspMul3Op::Smultt, a1, b1),
            ];
            return self.vec_from_words(w);
        }
        let mut halves = [a0; 2];
        for (half, (x, y)) in halves.iter_mut().zip([(a0, b0), (a1, b1)]) {
            let (lo, hi) = self.mul_long_raw(signed, x, y);
            *half = self.mov_to_d(lo, hi);
        }
        ValueRegs::two(halves[0], halves[1])
    }

    /// `swiden_low`/`uwiden_low`/`_high` to `ty`.
    fn vec_widen(&mut self, ty: Type, signed: bool, high: bool, x: ValueRegs) -> ValueRegs {
        let (w0, w1) = self.vec_half_words(x, u8::from(high));
        self.widen_words(ty, signed, w0, w1)
    }

    /// Two words (64 bits of `ty`'s half-width lanes, as an extending load
    /// gives them), widened to `ty`.
    fn vec_widen_words(&mut self, ty: Type, signed: bool, w0: Reg, w1: Reg) -> ValueRegs {
        self.widen_words(ty, signed, w0, w1)
    }

    /// `snarrow`/`unarrow` of two vectors of 16/32-bit lanes: saturate each
    /// lane (`ssat`/`usat`, which take a signed input as both narrows do)
    /// and pack, `a` into the low half.
    fn vec_narrow(&mut self, ty: Type, signed: bool, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let aw = self.vec_words(a);
        let bw = self.vec_words(b);
        let pairs = [
            (aw[0], aw[1]),
            (aw[2], aw[3]),
            (bw[0], bw[1]),
            (bw[2], bw[3]),
        ];
        let mut out = [aw[0]; 4];
        if ty.lane_bits() == 16 {
            let op = if signed { SatOp::Ssat } else { SatOp::Usat };
            for (o, (x, y)) in out.iter_mut().zip(pairs) {
                let x = self.sat_raw(op, 16, x);
                let y = self.sat_raw(op, 16, y);
                *o = self.pack_lo_halves(x, y);
            }
        } else {
            let op = if signed { SatOp::Ssat16 } else { SatOp::Usat16 };
            let spread = self.gen_u32(0x0001_0100);
            for (o, (x, y)) in out.iter_mut().zip(pairs) {
                *o = self.narrow_word_16(Some(op), x, y, spread);
            }
        }
        self.vec_from_words(out)
    }

    /// `iadd_pairwise` of 8-bit lanes, of 16-bit lanes (per word, `smuad` by
    /// `0x00010001` adds its two lanes) or of 32-bit lanes.
    fn vec_iadd_pairwise(&mut self, ty: Type, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let aw = self.vec_words(a);
        let bw = self.vec_words(b);
        let pairs = [
            (aw[0], aw[1]),
            (aw[2], aw[3]),
            (bw[0], bw[1]),
            (bw[2], bw[3]),
        ];
        if ty.lane_bits() == 8 {
            // Per word, the sums of byte pairs as halfwords (`uxtab16` adds
            // the odd bytes to the even ones), then their low bytes packed.
            let spread = self.gen_u32(0x0001_0100);
            let mut out = [aw[0]; 4];
            for (o, (x, y)) in out.iter_mut().zip(pairs) {
                let [x, y] = [x, y].map(|w| {
                    let even = self.ext_raw(ExtOp::Uxtb16, w);
                    self.ext_add_ror_raw(ExtAddOp::Uxtab16, even, w, 8)
                });
                *o = self.narrow_word_16(None, x, y, spread);
            }
            return self.vec_from_words(out);
        }
        let ones = if ty.lane_bits() == 16 {
            Some(self.gen_u32(0x0001_0001))
        } else {
            None
        };
        let mut out = [aw[0]; 4];
        for (o, (x, y)) in out.iter_mut().zip(pairs) {
            *o = match ones {
                Some(ones) => {
                    let x = self.dsp_mul_raw(DspMul3Op::Smuad, x, ones);
                    let y = self.dsp_mul_raw(DspMul3Op::Smuad, y, ones);
                    self.pack_lo_halves(x, y)
                }
                None => self.alu_rrr_raw(ALUOp::Add, x, y),
            };
        }
        self.vec_from_words(out)
    }

    /// `iadd_pairwise` of the widened halves of one vector (Wasm's
    /// `extadd_pairwise`) to `ty`: per word, `sxtab16`/`uxtab16` adds the
    /// odd bytes to the even ones; `smuad` by `0x00010001` or `uxtah` the
    /// two halfwords.
    fn vec_extadd_pairwise(&mut self, ty: Type, signed: bool, x: ValueRegs) -> ValueRegs {
        if ty.lane_bits() == 16 {
            let (ext, add) = if signed {
                (ExtOp::Sxtb16, ExtAddOp::Sxtab16)
            } else {
                (ExtOp::Uxtb16, ExtAddOp::Uxtab16)
            };
            self.vec_map_words1(x, |this, w| {
                let even = this.ext_raw(ext, w);
                this.ext_add_ror_raw(add, even, w, 8)
            })
        } else if signed {
            let ones = self.gen_u32(0x0001_0001);
            self.vec_map_words1(x, |this, w| this.dsp_mul_raw(DspMul3Op::Smuad, w, ones))
        } else {
            self.vec_map_words1(x, |this, w| {
                let hi = this.shift_raw(ShiftOp::Lsr, w, 16);
                this.ext_add_raw(ExtAddOp::Uxtah, hi, w)
            })
        }
    }

    /// Wasm's `i32x4.dot_i16x8_s`: `smuad` per word.
    fn vec_dot_i16x8(&mut self, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        self.vec_map_words(a, b, |this, x, y| this.dsp_mul_raw(DspMul3Op::Smuad, x, y))
    }

    /// A shift of 8/16/32-bit lanes by a constant.
    fn vec_shift_imm(&mut self, op: &ShiftOp, ty: Type, x: ValueRegs, n: u64) -> ValueRegs {
        let n = (n % u64::from(ty.lane_bits())) as u8;
        self.vec_shift_lanes(*op, ty, x, Ok(n))
    }

    /// A shift of 8/16/32-bit lanes by a register amount.
    fn vec_shift_reg(&mut self, op: &ShiftOp, ty: Type, x: ValueRegs, n: Reg) -> ValueRegs {
        let mask = ty.lane_bits() - 1;
        let n = self.alu_imm_raw(ALUOp::And, n, mask);
        self.vec_shift_lanes(*op, ty, x, Err(n))
    }

    /// `iabs` of 8/16-bit lanes (the larger, signed, of `x` and `-x`, by a
    /// parallel subtract and `sel`; `-MIN` is `MIN`, as wanted) or of 32-bit
    /// lanes (`(x ^ s) - s` with `s` the sign).
    fn vec_iabs(&mut self, ty: Type, x: ValueRegs) -> ValueRegs {
        let bits = ty.lane_bits();
        let zero = self.gpr_const(false);
        self.vec_map_words1(x, |this, w| {
            if bits == 32 {
                let s = this.shift_raw(ShiftOp::Asr, w, 31);
                let f = this.alu_rrr_raw(ALUOp::Eor, w, s);
                return this.alu_rrr_raw(ALUOp::Sub, f, s);
            }
            let op = Self::par_sub_op(bits, true);
            let neg = this.par_alu(op, zero, w);
            this.par_alu(op, w, neg);
            this.sel(w, neg)
        })
    }

    /// `avg_round` of 8/16-bit lanes: `(a + b + 1) >> 1` is
    /// `~((~a + ~b) >> 1)`, a halving add of the complements.
    fn vec_avg_round(&mut self, ty: Type, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let op = if ty.lane_bits() == 8 {
            ParAluOp::Uhadd8
        } else {
            ParAluOp::Uhadd16
        };
        self.vec_map_words(a, b, |this, x, y| {
            let x = this.mvn(x);
            let y = this.mvn(y);
            let h = this.par_alu(op, x, y);
            this.mvn(h)
        })
    }

    /// `sqmul_round_sat` of 16-bit lanes: `(a * b + 0x4000) >> 15`,
    /// saturated, is the high halfword of `qdadd(0x8000, a * b)`
    /// (`sat(0x8000 + sat(2 * a * b))`), per lane.
    fn vec_sqmul_round_sat(&mut self, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let round = self.gen_u32(0x8000);
        self.vec_map_words(a, b, |this, x, y| {
            let p0 = this.dsp_mul_raw(DspMul3Op::Smulbb, x, y);
            let p1 = this.dsp_mul_raw(DspMul3Op::Smultt, x, y);
            let t0 = this.qalu_raw(QAluOp::Qdadd, round, p0);
            let t1 = this.qalu_raw(QAluOp::Qdadd, round, p1);
            this.pkh_raw(PkhOp::Pkhtb, t1, t0, 16)
        })
    }

    /// `popcnt`: count the bits of each byte by the usual bit-parallel sums (of
    /// bit pairs, then nibbles, then bytes; no sum crosses a byte), then add the
    /// bytes of each lane.
    fn vec_popcnt(&mut self, ty: Type, x: ValueRegs) -> ValueRegs {
        let bits = ty.lane_bits();
        let m1 = self.gen_u32(0x5555_5555);
        let m2 = self.gen_u32(0x3333_3333);
        let m4 = self.gen_u32(0x0f0f_0f0f);
        // What to combine the bytes of wider lanes with.
        let combine = match bits {
            8 => None,
            16 => Some(self.gen_u32(0x00ff_00ff)),
            _ => Some(self.gen_u32(0x0101_0101)),
        };
        let mut words = self.vec_words(x);
        for word in &mut words {
            let w = *word;
            let t = self.shift_raw(ShiftOp::Lsr, w, 1);
            let t = self.alu_rrr_raw(ALUOp::And, t, m1);
            let w = self.alu_rrr_raw(ALUOp::Sub, w, t);
            let t = self.shift_raw(ShiftOp::Lsr, w, 2);
            let t = self.alu_rrr_raw(ALUOp::And, t, m2);
            let w = self.alu_rrr_raw(ALUOp::And, w, m2);
            let w = self.alu_rrr_raw(ALUOp::Add, w, t);
            let t = self.shift_raw(ShiftOp::Lsr, w, 4);
            let w = self.alu_rrr_raw(ALUOp::Add, w, t);
            let w = self.alu_rrr_raw(ALUOp::And, w, m4);
            *word = match combine {
                None => w,
                Some(mask) if bits == 16 => {
                    // The sums are in the high byte of each lane.
                    let t = self.shift_raw(ShiftOp::Lsl, w, 8);
                    let w = self.alu_rrr_raw(ALUOp::Add, w, t);
                    let w = self.shift_raw(ShiftOp::Lsr, w, 8);
                    self.alu_rrr_raw(ALUOp::And, w, mask)
                }
                Some(ones) => {
                    let w = self.mul_raw(w, ones);
                    self.shift_raw(ShiftOp::Lsr, w, 24)
                }
            };
        }
        if bits == 64 {
            let zero = self.gpr_const(false);
            for lane in words.chunks_mut(2) {
                lane[0] = self.alu_rrr_raw(ALUOp::Add, lane[0], lane[1]);
                lane[1] = zero;
            }
        }
        self.vec_from_words(words)
    }

    /// `{s,u}{add,sub}_sat` of 32- and 64-bit lanes.
    fn vec_sat_wide(
        &mut self,
        ty: Type,
        signed: bool,
        sub: bool,
        a: ValueRegs,
        b: ValueRegs,
    ) -> ValueRegs {
        if ty.lane_bits() == 32 {
            self.vec_map_words(a, b, |this, x, y| {
                this.sat_add_sub_words(signed, sub, [x], [y])[0]
            })
        } else {
            self.vec_map_halves(a, b, |this, x, y| this.sat_add_sub_words(signed, sub, x, y))
        }
    }

    /// `snarrow`/`unarrow`/`uunarrow` of 64-bit lanes: the low word of each lane,
    /// or the closest value if that isn't the whole lane.
    fn vec_narrow_i64x2(
        &mut self,
        from_signed: bool,
        to_signed: bool,
        a: ValueRegs,
        b: ValueRegs,
    ) -> ValueRegs {
        let mut out = [a.regs()[0]; 4];
        for (i, out) in out.iter_mut().enumerate() {
            let (lo, hi) = self.vec_half_words(if i < 2 { a } else { b }, i as u8 % 2);
            let limit = if from_signed {
                let sign = self.shift_raw(ShiftOp::Asr, hi, 31);
                if to_signed {
                    let max = self.gen_u32(0x7fff_ffff);
                    self.alu_rrr_raw(ALUOp::Eor, sign, max)
                } else {
                    self.mvn(sign)
                }
            } else {
                self.gpr_const(true)
            };
            let extension = if to_signed {
                self.shift_raw(ShiftOp::Asr, lo, 31)
            } else {
                self.gpr_const(false)
            };
            self.cmp_rr(hi, extension);
            *out = self.csel_reg(Cond::Eq, lo, limit);
        }
        self.vec_from_words(out)
    }

    /// `smulhi`/`umulhi`.
    fn vec_mulhi(&mut self, ty: Type, signed: bool, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        match ty.lane_bits() {
            8 => {
                let ext = if signed { ExtOp::Sxtb16 } else { ExtOp::Uxtb16 };
                let mask = self.gen_u32(0xff00_ff00);
                self.vec_map_words(a, b, |this, x, y| {
                    // The 16-bit products of the bytes 0 and 2, then 1 and 3.
                    let [even, odd] = [0, 8].map(|rotation| {
                        let x = this.ext_ror_raw(ext, x, rotation);
                        let y = this.ext_ror_raw(ext, y, rotation);
                        this.mul_word_16(x, y)
                    });
                    let even = this.ext_ror_raw(ExtOp::Uxtb16, even, 8);
                    let odd = this.alu_rrr_raw(ALUOp::And, odd, mask);
                    this.alu_rrr_raw(ALUOp::Orr, even, odd)
                })
            }
            16 => self.vec_map_words(a, b, |this, x, y| {
                let (lo, hi) = if signed {
                    (
                        this.dsp_mul_raw(DspMul3Op::Smulbb, x, y),
                        this.dsp_mul_raw(DspMul3Op::Smultt, x, y),
                    )
                } else {
                    let [x0, y0] = [x, y].map(|r| this.ext_raw(ExtOp::Uxth, r));
                    let [x1, y1] = [x, y].map(|r| this.shift_raw(ShiftOp::Lsr, r, 16));
                    (this.mul_raw(x0, y0), this.mul_raw(x1, y1))
                };
                this.pkh_raw(PkhOp::Pkhtb, hi, lo, 16)
            }),
            32 => self.vec_map_words(a, b, |this, x, y| this.mul_long_raw(signed, x, y).1),
            _ => self.vec_map_halves(a, b, |this, x, y| {
                let x = ValueRegs::two(x[0], x[1]);
                let y = ValueRegs::two(y[0], y[1]);
                let hi = if signed {
                    generated_code::constructor_smulhi_i64(this, x, y)
                } else {
                    generated_code::constructor_umulhi_i64(this, x, y)
                };
                [hi.regs()[0], hi.regs()[1]]
            }),
        }
    }

    /// `sqmul_round_sat` of 32-bit lanes: `(a * b + 2^30) >> 31`. That only
    /// overflows, to `i32::MIN`, for the square of `i32::MIN`, and has no other way
    /// to get that result.
    fn vec_sqmul_round_sat_i32x4(&mut self, a: ValueRegs, b: ValueRegs) -> ValueRegs {
        let round = self.gen_u32(1 << 30);
        let zero = self.gpr_const(false);
        let min = self.gen_u32(1 << 31);
        let max = self.mvn(min);
        self.vec_map_words(a, b, |this, x, y| {
            let (lo, hi) = this.mul_long_raw(true, x, y);
            let lo = this.alu_flags_raw(ALUOp::Add, lo, round);
            let hi = this.alu_rrr_raw(ALUOp::Adc, hi, zero);
            let lo = this.shift_raw(ShiftOp::Lsr, lo, 31);
            let hi = this.shift_raw(ShiftOp::Lsl, hi, 1);
            let result = this.alu_rrr_raw(ALUOp::Orr, hi, lo);
            this.cmp_rr(result, min);
            this.csel_reg(Cond::Eq, max, result)
        })
    }

    fn lane_32_or_64(&mut self, ty: Type) -> bool {
        ty.lane_bits() >= 32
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
        crate::isa::arm32::inst::regs::fp_reg(self.backend.is_thumb())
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

    /// Emit the compare sequence for a 64- or 128-bit `icmp` and return the ARM
    /// condition code that tests its result.
    ///
    /// A multi-word `subs`/`sbcs` sets N, V and C correctly for the full value
    /// but its Z flag only reflects the highest word, so it's only usable for
    /// the conditions that don't depend on Z (lt/ge/lo/hs). The gt/le/hi/ls
    /// forms are obtained by swapping the operands, and eq/ne use a separate
    /// `eor`/`orrs` reduction.
    fn lower_icmp_wide(&mut self, cc: &IntCC, a: ValueRegs, b: ValueRegs) -> Cond {
        if matches!(cc, IntCC::Equal | IntCC::NotEqual) {
            let mut diffs = SmallVec::<[Reg; 4]>::new();
            for (&a, &b) in a.regs().iter().zip(b.regs()) {
                diffs.push(self.alu_raw(ALUOp::Eor, false, a, b));
            }
            let (last, rest) = diffs[1..].split_last().unwrap();
            let mut diff = diffs[0];
            for &d in rest {
                diff = self.alu_raw(ALUOp::Orr, false, diff, d);
            }
            // `orrs` sets Z iff all words are equal, i.e. a == b.
            let _ = self.alu_raw(ALUOp::Orr, true, diff, *last);
            return if matches!(cc, IntCC::Equal) {
                Cond::Eq
            } else {
                Cond::Ne
            };
        }
        // x - y, then test `cond`.
        let (x, y, cond) = match cc {
            IntCC::SignedLessThan => (a, b, Cond::Lt),
            IntCC::SignedGreaterThanOrEqual => (a, b, Cond::Ge),
            IntCC::SignedGreaterThan => (b, a, Cond::Lt),
            IntCC::SignedLessThanOrEqual => (b, a, Cond::Ge),
            IntCC::UnsignedLessThan => (a, b, Cond::Lo),
            IntCC::UnsignedGreaterThanOrEqual => (a, b, Cond::Hs),
            IntCC::UnsignedGreaterThan => (b, a, Cond::Lo),
            IntCC::UnsignedLessThanOrEqual => (b, a, Cond::Hs),
            IntCC::Equal | IntCC::NotEqual => unreachable!(),
        };
        let mut op = ALUOp::Sub;
        for (&x, &y) in x.regs().iter().zip(y.regs()) {
            let _ = self.alu_raw(op, true, x, y);
            op = ALUOp::Sbc;
        }
        cond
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
