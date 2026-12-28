//! Rare operations, expressed by simpler ones before lowering.
//!
//! This covers calculations with `f16`, for which there are no instructions, some operations on
//! `i128`, and rotates of vector lanes.

use super::soft_float::{infinity, pow2, without_float};
use crate::cursor::{Cursor, FuncCursor};
use crate::ir::condcodes::IntCC;
use crate::ir::types::{F16, F32, F64, I8, I32, I64, I128};
use crate::ir::{
    Function, Inst, InstBuilder, InstructionData, MemFlagsData, Opcode, TrapCode, Type, Value,
    ValueDef,
};
use crate::trace;
use alloc::vec::Vec;

/// Returns a copy of `func` without these operations, or `None` if it doesn't have any.
///
/// The control flow of the copy can be different.
pub(super) fn run(func: &Function) -> Option<Function> {
    func.layout
        .blocks()
        .flat_map(|block| func.layout.block_insts(block))
        .find(|&inst| is_expanded(func, inst))?;

    let mut func = func.clone();
    let mut pass = Expand {
        pos: FuncCursor::new(&mut func),
    };
    while pass.pos.next_block().is_some() {
        while let Some(inst) = pass.pos.next_inst() {
            if is_expanded(pass.pos.func, inst) {
                pass.pos.set_srcloc(pass.pos.func.srcloc(inst));
                let result = pass.expand(inst);
                pass.replace(inst, result);
            }
        }
    }
    func.dfg.resolve_all_aliases();
    trace!("with expanded operations:\n{}", func.display());
    Some(func)
}

fn is_expanded(func: &Function, inst: Inst) -> bool {
    let dfg = &func.dfg;
    let opcode = dfg.insts[inst].opcode();
    let from = dfg.inst_args(inst).first().map(|&x| dfg.value_type(x));
    let to = dfg.inst_results(inst).first().map(|&x| dfg.value_type(x));
    let (Some(from), Some(to)) = (from, to) else {
        return false;
    };
    match opcode {
        Opcode::Udiv | Opcode::Sdiv | Opcode::Urem | Opcode::Srem => to == I128,
        Opcode::Rotl | Opcode::Rotr => to.is_vector() && to.bits() == 128,
        Opcode::FcvtFromSint | Opcode::FcvtFromUint => from == I128 || to == F16,
        Opcode::FcvtToSint | Opcode::FcvtToUint | Opcode::FcvtToSintSat | Opcode::FcvtToUintSat => {
            to == I128 || from == F16
        }
        Opcode::Fpromote => (from, to) == (F16, F64),
        Opcode::Fadd
        | Opcode::Fsub
        | Opcode::Fmul
        | Opcode::Fdiv
        | Opcode::Sqrt
        | Opcode::Fma
        | Opcode::Ceil
        | Opcode::Floor
        | Opcode::Trunc
        | Opcode::Nearest
        | Opcode::Fmin
        | Opcode::Fmax
        | Opcode::Fcmp
        | Opcode::Fneg
        | Opcode::Fabs
        | Opcode::Fcopysign => from == F16,
        _ => false,
    }
}

struct Expand<'a> {
    pos: FuncCursor<'a>,
}

impl Expand<'_> {
    /// Emit the replacement for the result of `inst`.
    fn expand(&mut self, inst: Inst) -> Value {
        let dfg = &self.pos.func.dfg;
        let data = dfg.insts[inst];
        let opcode = data.opcode();
        let to = dfg.value_type(dfg.first_result(inst));
        let args = dfg.inst_args(inst).to_vec();

        match opcode {
            Opcode::Udiv => self.divide(inst, args[0], args[1]).0,
            Opcode::Urem => self.divide(inst, args[0], args[1]).1,
            Opcode::Sdiv => self.sdiv(inst, args[0], args[1]),
            Opcode::Srem => self.srem(inst, args[0], args[1]),
            Opcode::Rotl | Opcode::Rotr => self.rotate_lanes(opcode, args[0], args[1]),
            Opcode::Fpromote => {
                let single = self.pos.ins().fpromote(F32, args[0]);
                self.pos.ins().fpromote(F64, single)
            }
            Opcode::FcvtFromSint | Opcode::FcvtFromUint => {
                let signed = opcode == Opcode::FcvtFromSint;
                // Integers that aren't exact as an `f32` are too large for an `f16`, so rounding
                // twice is no problem.
                let ty = if to == F16 { F32 } else { to };
                let float = if self.ty(args[0]) == I128 {
                    self.from_i128(signed, args[0], ty)
                } else if signed {
                    self.pos.ins().fcvt_from_sint(ty, args[0])
                } else {
                    self.pos.ins().fcvt_from_uint(ty, args[0])
                };
                if to == F16 {
                    self.pos.ins().fdemote(F16, float)
                } else {
                    float
                }
            }
            Opcode::FcvtToSint
            | Opcode::FcvtToUint
            | Opcode::FcvtToSintSat
            | Opcode::FcvtToUintSat => {
                let mut x = args[0];
                if self.ty(x) == F16 {
                    x = self.pos.ins().fpromote(F32, x);
                }
                match opcode {
                    _ if to == I128 => {
                        let signed = matches!(opcode, Opcode::FcvtToSint | Opcode::FcvtToSintSat);
                        let sat = matches!(opcode, Opcode::FcvtToSintSat | Opcode::FcvtToUintSat);
                        self.to_i128(signed, sat, x)
                    }
                    Opcode::FcvtToSint => self.pos.ins().fcvt_to_sint(to, x),
                    Opcode::FcvtToUint => self.pos.ins().fcvt_to_uint(to, x),
                    Opcode::FcvtToSintSat => self.pos.ins().fcvt_to_sint_sat(to, x),
                    _ => self.pos.ins().fcvt_to_uint_sat(to, x),
                }
            }
            Opcode::Fneg | Opcode::Fabs | Opcode::Fcopysign => self.change_f16_sign(opcode, &args),
            _ => self.calculate_f16(data, &args),
        }
    }

    /// Replace the result of `inst` by `new` and remove it.
    fn replace(&mut self, inst: Inst, new: Value) {
        let dfg = &mut self.pos.func.dfg;
        let result = dfg.first_result(inst);
        dfg.clear_results(inst);
        dfg.change_to_alias(result, new);
        self.pos.remove_inst_and_step_back();
    }

    fn ty(&self, value: Value) -> Type {
        self.pos.func.dfg.value_type(value)
    }

    fn i128_const(&mut self, value: u128) -> Value {
        let lo = self.pos.ins().iconst(I64, value as i64);
        let hi = self.pos.ins().iconst(I64, (value >> 64) as i64);
        self.pos.ins().iconcat(lo, hi)
    }

    fn is_negative(&mut self, x: Value) -> Value {
        let ty = self.ty(x);
        let zero = if ty == I128 {
            self.i128_const(0)
        } else {
            self.pos.ins().iconst(ty, 0)
        };
        self.pos.ins().icmp(IntCC::SignedLessThan, x, zero)
    }

    fn negate_if(&mut self, condition: Value, x: Value) -> Value {
        let negated = self.pos.ins().ineg(x);
        self.pos.ins().select(condition, negated, x)
    }

    /// The quotient and remainder of two unsigned `i128`s. This moves `inst` to a new block, which
    /// has them as parameters.
    fn divide(&mut self, inst: Inst, x: Value, y: Value) -> (Value, Value) {
        self.pos.ins().trapz(y, TrapCode::INTEGER_DIVISION_BY_ZERO);

        let dfg = &mut self.pos.func.dfg;
        let [narrow, wide, start, body, done] = [(); 5].map(|()| dfg.make_block());
        let done_q = dfg.append_block_param(done, I128);
        let done_r = dfg.append_block_param(done, I128);
        let body_q = dfg.append_block_param(body, I128);
        let body_r = dfg.append_block_param(body, I128);
        let body_y = dfg.append_block_param(body, I128);
        let body_n = dfg.append_block_param(body, I32);

        self.pos.func.layout.split_block(done, inst);
        for block in [narrow, wide, start, body] {
            self.pos.func.layout.insert_block(block, done);
        }

        // The cursor is at `inst`, which now is in `done`.
        let before = self.pos.func.layout.prev_block(narrow).unwrap();
        self.pos.goto_bottom(before);
        let (x_lo, x_hi) = self.pos.ins().isplit(x);
        let (y_lo, y_hi) = self.pos.ins().isplit(y);
        let high = self.pos.ins().bor(x_hi, y_hi);
        self.pos.ins().brif(high, wide, &[], narrow, &[]);

        self.pos.goto_bottom(narrow);
        let q = self.pos.ins().udiv(x_lo, y_lo);
        let product = self.pos.ins().imul(q, y_lo);
        let r = self.pos.ins().isub(x_lo, product);
        let q = self.pos.ins().uextend(I128, q);
        let r = self.pos.ins().uextend(I128, r);
        self.pos.ins().jump(done, &[q.into(), r.into()]);

        self.pos.goto_bottom(wide);
        let zero = self.i128_const(0);
        let less = self.pos.ins().icmp(IntCC::UnsignedLessThan, x, y);
        self.pos
            .ins()
            .brif(less, done, &[zero.into(), x.into()], start, &[]);

        // Long division, starting with the highest bit of the quotient that can be set.
        self.pos.goto_bottom(start);
        let x_zeros = self.pos.ins().clz(x);
        let x_zeros = self.pos.ins().ireduce(I32, x_zeros);
        let y_zeros = self.pos.ins().clz(y);
        let y_zeros = self.pos.ins().ireduce(I32, y_zeros);
        let n = self.pos.ins().isub(y_zeros, x_zeros);
        let shifted = self.pos.ins().ishl(y, n);
        self.pos
            .ins()
            .jump(body, &[zero.into(), x.into(), shifted.into(), n.into()]);

        self.pos.goto_bottom(body);
        let cond = IntCC::UnsignedGreaterThanOrEqual;
        let fits = self.pos.ins().icmp(cond, body_r, body_y);
        let difference = self.pos.ins().isub(body_r, body_y);
        let r = self.pos.ins().select(fits, difference, body_r);
        let q = self.pos.ins().iadd(body_q, body_q);
        let bit = self.pos.ins().uextend(I128, fits);
        let q = self.pos.ins().bor(q, bit);
        let one = self.pos.ins().iconst(I32, 1);
        let next_y = self.pos.ins().ushr(body_y, one);
        let next_n = self.pos.ins().isub(body_n, one);
        self.pos.ins().brif(
            body_n,
            body,
            &[q.into(), r.into(), next_y.into(), next_n.into()],
            done,
            &[q.into(), r.into()],
        );

        self.pos.goto_inst(inst);
        (done_q, done_r)
    }

    fn sdiv(&mut self, inst: Inst, x: Value, y: Value) -> Value {
        let min = self.i128_const(1 << 127);
        let minus_one = self.i128_const(u128::MAX);
        let x_is_min = self.pos.ins().icmp(IntCC::Equal, x, min);
        let y_is_minus_one = self.pos.ins().icmp(IntCC::Equal, y, minus_one);
        let overflow = self.pos.ins().band(x_is_min, y_is_minus_one);
        self.pos.ins().trapnz(overflow, TrapCode::INTEGER_OVERFLOW);

        let x_abs = self.pos.ins().iabs(x);
        let y_abs = self.pos.ins().iabs(y);
        let quotient = self.divide(inst, x_abs, y_abs).0;
        let signs = self.pos.ins().bxor(x, y);
        let negative = self.is_negative(signs);
        self.negate_if(negative, quotient)
    }

    fn srem(&mut self, inst: Inst, x: Value, y: Value) -> Value {
        let x_abs = self.pos.ins().iabs(x);
        let y_abs = self.pos.ins().iabs(y);
        let remainder = self.divide(inst, x_abs, y_abs).1;
        let negative = self.is_negative(x);
        self.negate_if(negative, remainder)
    }

    fn rotate_lanes(&mut self, opcode: Opcode, x: Value, amount: Value) -> Value {
        let dfg = &self.pos.func.dfg;
        let constant = match dfg.value_def(amount) {
            ValueDef::Result(inst, _) => match dfg.insts[inst] {
                InstructionData::UnaryImm {
                    opcode: Opcode::Iconst,
                    imm,
                } => Some(imm.bits()),
                _ => None,
            },
            _ => None,
        };
        // Shift amounts are used modulo the size of a lane.
        let (amount, inverse) = match constant {
            Some(n) => (
                self.pos.ins().iconst(I8, n & 0x3f),
                self.pos.ins().iconst(I8, n.wrapping_neg() & 0x3f),
            ),
            None => (amount, self.pos.ins().ineg(amount)),
        };
        let (left, right) = match opcode {
            Opcode::Rotl => (amount, inverse),
            _ => (inverse, amount),
        };
        let left = self.pos.ins().ishl(x, left);
        let right = self.pos.ins().ushr(x, right);
        self.pos.ins().bor(left, right)
    }

    fn from_i128(&mut self, signed: bool, x: Value, to: Type) -> Value {
        let magnitude = if signed { self.pos.ins().iabs(x) } else { x };
        // Take the highest 64 bits, starting with the first one that is set, and set the lowest one
        // if any of those below is, so that the conversion of these bits rounds correctly.
        let zeros = self.pos.ins().clz(magnitude);
        let zeros = self.pos.ins().ireduce(I32, zeros);
        let normalized = self.pos.ins().ishl(magnitude, zeros);
        let (lo, hi) = self.pos.ins().isplit(normalized);
        let zero = self.pos.ins().iconst(I64, 0);
        let sticky = self.pos.ins().icmp(IntCC::NotEqual, lo, zero);
        let sticky = self.pos.ins().uextend(I64, sticky);
        let bits = self.pos.ins().bor(hi, sticky);
        let float = self.pos.ins().fcvt_from_uint(to, bits);

        // Multiply by `2^(64 - zeros)`.
        let int = without_float(to);
        let fraction_bits = if to == F32 { 23 } else { 52 };
        let bias = if to == F32 { 127 } else { 1023 };
        let max = self.pos.ins().iconst(I32, bias + 64);
        let exponent = self.pos.ins().isub(max, zeros);
        let exponent = if int == I64 {
            self.pos.ins().uextend(I64, exponent)
        } else {
            exponent
        };
        let fraction_bits = self.pos.ins().iconst(I32, fraction_bits);
        let factor = self.pos.ins().ishl(exponent, fraction_bits);
        let factor = self.pos.ins().bitcast(to, MemFlagsData::new(), factor);
        let result = self.pos.ins().fmul(float, factor);
        if signed {
            let negative = self.is_negative(x);
            let negated = self.pos.ins().fneg(result);
            self.pos.ins().select(negative, negated, result)
        } else {
            result
        }
    }

    /// Conversion to an `i128`, which either saturates or traps for values out of range.
    fn to_i128(&mut self, signed: bool, sat: bool, x: Value) -> Value {
        let from = self.ty(x);
        let int = without_float(from);
        let (fraction_bits, bias) = if from == F32 { (23, 127) } else { (52, 1023) };
        let bits = self.pos.ins().bitcast(int, MemFlagsData::new(), x);
        let negative = self.is_negative(bits);
        let sign = self.pos.ins().iconst(int, sign_bit(int));
        let magnitude = self.pos.ins().band_not(bits, sign);
        let infinity = self.pos.ins().iconst(int, infinity(from));
        let cond = IntCC::UnsignedGreaterThan;
        let is_nan = self.pos.ins().icmp(cond, magnitude, infinity);
        if !sat {
            let code = TrapCode::BAD_CONVERSION_TO_INTEGER;
            self.pos.ins().trapnz(is_nan, code);
        }

        // The magnitudes of the first values that are out of range. For negative numbers this is the
        // next float after -2^127, or -1.
        let positive_limit = pow2(from, 128 - u32::from(signed));
        let negative_limit = if signed {
            positive_limit + 1
        } else {
            pow2(from, 0)
        };
        let positive_limit = self.pos.ins().iconst(int, positive_limit);
        let negative_limit = self.pos.ins().iconst(int, negative_limit);
        let limit = self
            .pos
            .ins()
            .select(negative, negative_limit, positive_limit);
        let cond = IntCC::UnsignedGreaterThanOrEqual;
        let out_of_range = self.pos.ins().icmp(cond, magnitude, limit);
        if !sat {
            let code = TrapCode::INTEGER_OVERFLOW;
            self.pos.ins().trapnz(out_of_range, code);
        }

        // Shift the fraction with its implicit bit to its place.
        let fraction_bits_value = self.pos.ins().iconst(I32, fraction_bits);
        let exponent = self.pos.ins().ushr(magnitude, fraction_bits_value);
        let exponent = if int == I64 {
            self.pos.ins().ireduce(I32, exponent)
        } else {
            exponent
        };
        let implicit = self.pos.ins().iconst(int, 1 << fraction_bits);
        let mask = self.pos.ins().iconst(int, (1 << fraction_bits) - 1);
        let fraction = self.pos.ins().band(magnitude, mask);
        let fraction = self.pos.ins().bor(fraction, implicit);
        let fraction = self.pos.ins().uextend(I128, fraction);
        let integer_exponent = self.pos.ins().iconst(I32, bias + fraction_bits);
        let left = self.pos.ins().isub(exponent, integer_exponent);
        let right = self.pos.ins().isub(integer_exponent, exponent);
        let large = self.pos.ins().ishl(fraction, left);
        let small = self.pos.ins().ushr(fraction, right);
        let is_small = self.is_negative(left);
        let value = self.pos.ins().select(is_small, small, large);
        let zero = self.i128_const(0);
        let bias = self.pos.ins().iconst(I32, bias);
        let below_one = self.pos.ins().icmp(IntCC::UnsignedLessThan, exponent, bias);
        let mut result = self.pos.ins().select(below_one, zero, value);
        if signed {
            result = self.negate_if(negative, result);
        }
        if sat {
            let (min, max) = I128.bounds(signed);
            let min = self.i128_const(min);
            let max = self.i128_const(max);
            let limit = self.pos.ins().select(negative, min, max);
            let limit = self.pos.ins().select(is_nan, zero, limit);
            // A NaN is above both limits, too.
            result = self.pos.ins().select(out_of_range, limit, result);
        }
        result
    }

    fn change_f16_sign(&mut self, opcode: Opcode, args: &[Value]) -> Value {
        let int = without_float(F16);
        let flags = MemFlagsData::new();
        let bits = self.pos.ins().bitcast(int, flags, args[0]);
        let mask = self.pos.ins().iconst(int, 1 << 15);
        let result = match opcode {
            Opcode::Fneg => self.pos.ins().bxor(bits, mask),
            Opcode::Fabs => self.pos.ins().band_not(bits, mask),
            _ => {
                let sign = self.pos.ins().bitcast(int, flags, args[1]);
                self.pos.ins().bitselect(mask, sign, bits)
            }
        };
        self.pos.ins().bitcast(F16, flags, result)
    }

    /// Do a calculation on `f16`s with a larger type. An `f32` has more than twice as many bits, so
    /// rounding its result again is the same as rounding the exact one.
    fn calculate_f16(&mut self, data: InstructionData, args: &[Value]) -> Value {
        // The exact product of two `f16`s fits in an `f64`, and so do all bits of the sum that can
        // influence how it is rounded to an `f16`.
        let wide = if data.opcode() == Opcode::Fma {
            F64
        } else {
            F32
        };
        let mut x = Vec::with_capacity(args.len());
        for &arg in args {
            let mut arg = self.pos.ins().fpromote(F32, arg);
            if wide == F64 {
                arg = self.pos.ins().fpromote(F64, arg);
            }
            x.push(arg);
        }
        let result = match data.opcode() {
            Opcode::Fcmp => {
                let InstructionData::FloatCompare { cond, .. } = data else {
                    unreachable!()
                };
                return self.pos.ins().fcmp(cond, x[0], x[1]);
            }
            Opcode::Fma => {
                let product = self.pos.ins().fmul(x[0], x[1]);
                self.pos.ins().fadd(product, x[2])
            }
            Opcode::Fadd => self.pos.ins().fadd(x[0], x[1]),
            Opcode::Fsub => self.pos.ins().fsub(x[0], x[1]),
            Opcode::Fmul => self.pos.ins().fmul(x[0], x[1]),
            Opcode::Fdiv => self.pos.ins().fdiv(x[0], x[1]),
            Opcode::Fmin => self.pos.ins().fmin(x[0], x[1]),
            Opcode::Fmax => self.pos.ins().fmax(x[0], x[1]),
            Opcode::Sqrt => self.pos.ins().sqrt(x[0]),
            Opcode::Ceil => self.pos.ins().ceil(x[0]),
            Opcode::Floor => self.pos.ins().floor(x[0]),
            Opcode::Trunc => self.pos.ins().trunc(x[0]),
            Opcode::Nearest => self.pos.ins().nearest(x[0]),
            opcode => unreachable!("{opcode}"),
        };
        self.pos.ins().fdemote(F16, result)
    }
}

/// The sign bit of a float with the size of `int`.
fn sign_bit(int: Type) -> i64 {
    if int == I64 { i64::MIN } else { 1 << 31 }
}
