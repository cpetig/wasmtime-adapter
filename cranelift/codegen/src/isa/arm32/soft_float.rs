//! Code for cores without floating-point registers (the `soft_float` setting).
//!
//! The register class of a type is the same for all cores, so before lowering, this pass rewrites
//! the function to one that has integers of the same size instead of floats. Simple operations are
//! done on the bits, and all others are library calls. As a result, floats are passed as in the base
//! variant of the AAPCS.
//!
//! The rewritten instructions first use `bitcast`s between floats and integers, so that all types are
//! right at any time. These become useless when the types of all values are changed at the end.

use crate::cursor::{Cursor, FuncCursor};
use crate::ir::condcodes::{FloatCC, IntCC};
use crate::ir::types::{F16, F32, F64, I8, I16, I32, I64};
use crate::ir::{
    ExtFuncData, ExternalName, FuncRef, Function, Inst, InstBuilder, InstructionData, LibCall,
    MemFlagsData, Opcode, TrapCode, Type, Value,
};
use crate::isa::CallConv;
use crate::result::{CodegenError, CodegenResult};
use crate::settings::Flags;
use crate::trace;
use crate::verifier::verify_function;
use alloc::vec::Vec;

/// Returns a copy of `func` without floats.
pub(super) fn run(
    func: &Function,
    flags: &Flags,
    default_call_conv: CallConv,
) -> CodegenResult<Function> {
    let mut func = func.clone();
    if let Some(ty) = func
        .dfg
        .values()
        .map(|value| func.dfg.value_type(value))
        .find(|ty| ty.is_vector())
    {
        return Err(CodegenError::Unsupported(alloc::format!(
            "vectors on arm32 without floating-point registers: {ty}"
        )));
    }

    let mut pass = SoftFloat {
        pos: FuncCursor::new(&mut func),
        libcalls: Vec::new(),
        call_conv: CallConv::for_libcall(flags, default_call_conv),
        colocated: flags.use_colocated_libcalls(),
    };
    while pass.pos.next_block().is_some() {
        while let Some(inst) = pass.pos.next_inst() {
            pass.pos.set_srcloc(pass.pos.func.srcloc(inst));
            if let Some(new) = pass.rewrite(inst) {
                pass.replace(inst, new);
            }
        }
    }

    func.dfg.map_value_types(without_float);
    let stencil = &mut func.stencil;
    let signatures = stencil.dfg.signatures.values_mut();
    for sig in signatures.chain([&mut stencil.signature]) {
        for param in sig.params.iter_mut().chain(&mut sig.returns) {
            param.value_type = without_float(param.value_type);
        }
    }
    let mut pos = FuncCursor::new(&mut func);
    while pos.next_block().is_some() {
        while let Some(inst) = pos.next_inst() {
            if pos.func.dfg.insts[inst].opcode() == Opcode::Bitcast {
                let arg = pos.func.dfg.inst_args(inst)[0];
                let result = pos.func.dfg.first_result(inst);
                if pos.func.dfg.value_type(arg) == pos.func.dfg.value_type(result) {
                    pos.func.dfg.clear_results(inst);
                    pos.func.dfg.change_to_alias(result, arg);
                    pos.remove_inst_and_step_back();
                }
            }
        }
    }
    func.dfg.resolve_all_aliases();
    trace!("without floats:\n{}", func.display());
    if flags.enable_verifier() {
        verify_function(&func, flags)?;
    }
    Ok(func)
}

/// The type that holds a value of type `ty` after this pass.
pub(super) fn without_float(ty: Type) -> Type {
    match ty {
        F16 => I16,
        F32 => I32,
        F64 => I64,
        // An `f128` already is in integer registers.
        ty => ty,
    }
}

fn is_float(ty: Type) -> bool {
    without_float(ty) != ty
}

/// The bits of a power of two.
pub(super) fn pow2(ty: Type, exponent: u32) -> i64 {
    match ty {
        F32 => i64::from((127 + exponent) << 23),
        F64 => i64::from(1023 + exponent) << 52,
        _ => unreachable!(),
    }
}

/// The bits of infinity.
pub(super) fn infinity(ty: Type) -> i64 {
    match ty {
        F16 => 0x7c00,
        F32 => 0x7f80_0000,
        F64 => 0x7ff0_0000_0000_0000,
        _ => unreachable!(),
    }
}

/// The highest bit of the fraction, which is set in quiet NaNs.
fn quiet_bit(ty: Type) -> i64 {
    match ty {
        F16 => 1 << 9,
        F32 => 1 << 22,
        F64 => 1 << 51,
        _ => unreachable!(),
    }
}

struct SoftFloat<'a> {
    pos: FuncCursor<'a>,
    /// The library functions that are already declared.
    libcalls: Vec<(LibCall, FuncRef)>,
    call_conv: CallConv,
    colocated: bool,
}

impl SoftFloat<'_> {
    /// Emit the replacement for the result of `inst`, or return `None` to keep the instruction.
    fn rewrite(&mut self, inst: Inst) -> Option<Value> {
        let dfg = &self.pos.func.dfg;
        let data = dfg.insts[inst];
        let to = dfg.value_type(*dfg.inst_results(inst).first()?);
        let args = dfg.inst_args(inst);
        let from = args.first().map(|&arg| dfg.value_type(arg));

        match data {
            InstructionData::UnaryIeee16 { imm, .. } => {
                return Some(self.float_const(F16, imm.bits().into()));
            }
            InstructionData::UnaryIeee32 { imm, .. } => {
                return Some(self.float_const(F32, imm.bits().into()));
            }
            InstructionData::UnaryIeee64 { imm, .. } => {
                return Some(self.float_const(F64, imm.bits() as i64));
            }
            _ => {}
        }
        if !is_float(to) && !from.is_some_and(is_float) {
            return None;
        }
        let args: Vec<Value> = args.to_vec();
        // The library function for the type of the operands.
        let choose = |f32, f64| match from {
            Some(F32) => Some(f32),
            Some(F64) => Some(f64),
            _ => None,
        };

        let libcall = match data.opcode() {
            Opcode::Fadd => choose(LibCall::FaddF32, LibCall::FaddF64)?,
            Opcode::Fsub => choose(LibCall::FsubF32, LibCall::FsubF64)?,
            Opcode::Fmul => choose(LibCall::FmulF32, LibCall::FmulF64)?,
            Opcode::Fdiv => choose(LibCall::FdivF32, LibCall::FdivF64)?,
            Opcode::Sqrt => choose(LibCall::SqrtF32, LibCall::SqrtF64)?,
            Opcode::Fma => choose(LibCall::FmaF32, LibCall::FmaF64)?,
            Opcode::Ceil => choose(LibCall::CeilF32, LibCall::CeilF64)?,
            Opcode::Floor => choose(LibCall::FloorF32, LibCall::FloorF64)?,
            Opcode::Trunc => choose(LibCall::TruncF32, LibCall::TruncF64)?,
            Opcode::Nearest => choose(LibCall::NearestF32, LibCall::NearestF64)?,
            Opcode::Fpromote => match (from?, to) {
                (F16, F32) => LibCall::PromoteF16F32,
                (F32, F64) => LibCall::PromoteF32F64,
                (F16, F64) => {
                    let single = self.call(LibCall::PromoteF16F32, &args);
                    return Some(self.call(LibCall::PromoteF32F64, &[single]));
                }
                _ => return None,
            },
            Opcode::Fdemote => match (from?, to) {
                (F32, F16) => LibCall::DemoteF32F16,
                (F64, F16) => LibCall::DemoteF64F16,
                (F64, F32) => LibCall::DemoteF64F32,
                _ => return None,
            },
            Opcode::Fcmp => {
                let InstructionData::FloatCompare { cond, .. } = data else {
                    unreachable!()
                };
                if from == Some(F16) {
                    return None;
                }
                return Some(self.fcmp(cond, args[0], args[1]));
            }
            Opcode::Fneg | Opcode::Fabs | Opcode::Fcopysign => {
                return Some(self.change_sign(data.opcode(), &args));
            }
            Opcode::Fmin => return Some(self.minmax(IntCC::SignedLessThan, args[0], args[1])),
            Opcode::Fmax => return Some(self.minmax(IntCC::SignedGreaterThan, args[0], args[1])),
            Opcode::FcvtFromSint => return self.from_int(true, args[0], to),
            Opcode::FcvtFromUint => return self.from_int(false, args[0], to),
            Opcode::FcvtToSint => return self.to_int(true, false, args[0], to),
            Opcode::FcvtToUint => return self.to_int(false, false, args[0], to),
            Opcode::FcvtToSintSat => return self.to_int(true, true, args[0], to),
            Opcode::FcvtToUintSat => return self.to_int(false, true, args[0], to),
            // Loads, stores, calls, `select`, bitwise operations and so on are the same for
            // integers.
            _ => return None,
        };
        Some(self.call(libcall, &args))
    }

    /// Replace the result of `inst` by `new` and remove it.
    fn replace(&mut self, inst: Inst, new: Value) {
        let dfg = &mut self.pos.func.dfg;
        let result = dfg.first_result(inst);
        dfg.clear_results(inst);
        dfg.change_to_alias(result, new);
        self.pos.remove_inst_and_step_back();
    }

    fn call(&mut self, libcall: LibCall, args: &[Value]) -> Value {
        let known = self.libcalls.iter().find(|(known, _)| *known == libcall);
        let func_ref = match known {
            Some((_, func_ref)) => *func_ref,
            None => {
                let signature = libcall.signature(self.call_conv, I32);
                let signature = self.pos.func.import_signature(signature);
                let func_ref = self.pos.func.import_function(ExtFuncData {
                    name: ExternalName::LibCall(libcall),
                    signature,
                    colocated: self.colocated,
                    patchable: false,
                });
                self.libcalls.push((libcall, func_ref));
                func_ref
            }
        };
        let call = self.pos.ins().call(func_ref, args);
        self.pos.func.dfg.first_result(call)
    }

    fn ty(&self, value: Value) -> Type {
        self.pos.func.dfg.value_type(value)
    }

    fn cast(&mut self, ty: Type, value: Value) -> Value {
        self.pos.ins().bitcast(ty, MemFlagsData::new(), value)
    }

    /// The bits of a float.
    fn bits(&mut self, value: Value) -> Value {
        let ty = without_float(self.ty(value));
        self.cast(ty, value)
    }

    fn float_const(&mut self, ty: Type, bits: i64) -> Value {
        let bits = self.pos.ins().iconst(without_float(ty), bits);
        self.cast(ty, bits)
    }

    /// The bits of a float without its sign.
    fn magnitude(&mut self, bits: Value) -> Value {
        let ty = self.ty(bits);
        let sign = self.sign_mask(ty);
        self.pos.ins().band_not(bits, sign)
    }

    fn sign_mask(&mut self, int: Type) -> Value {
        let mask = match int {
            I16 => 1 << 15,
            I32 => 1 << 31,
            I64 => i64::MIN,
            _ => unreachable!(),
        };
        self.pos.ins().iconst(int, mask)
    }

    fn is_nan(&mut self, ty: Type, magnitude: Value) -> Value {
        let infinity = self.pos.ins().iconst(without_float(ty), infinity(ty));
        self.pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, magnitude, infinity)
    }

    fn change_sign(&mut self, opcode: Opcode, args: &[Value]) -> Value {
        let ty = self.ty(args[0]);
        let bits = self.bits(args[0]);
        let mask = self.sign_mask(without_float(ty));
        let result = match opcode {
            Opcode::Fneg => self.pos.ins().bxor(bits, mask),
            Opcode::Fabs => self.pos.ins().band_not(bits, mask),
            Opcode::Fcopysign => {
                let sign = self.bits(args[1]);
                let sign = self.pos.ins().band(sign, mask);
                let magnitude = self.pos.ins().band_not(bits, mask);
                self.pos.ins().bor(magnitude, sign)
            }
            _ => unreachable!(),
        };
        self.cast(ty, result)
    }

    fn fcmp(&mut self, cond: FloatCC, x: Value, y: Value) -> Value {
        let double = self.ty(x) == F64;
        let mut test = |libcall_f32, libcall_f64, int_cc| {
            let libcall = if double { libcall_f64 } else { libcall_f32 };
            let result = self.call(libcall, &[x, y]);
            let zero = self.pos.ins().iconst(I32, 0);
            self.pos.ins().icmp(int_cc, result, zero)
        };
        // The condition `C` holds if `int_cc` does for the result and zero. The functions return a
        // value that makes the comparison they are named after false if an operand is a NaN, so the
        // unordered conditions are the inverse of the opposite ones.
        use LibCall::*;
        match cond {
            FloatCC::Equal => test(EqF32, EqF64, IntCC::Equal),
            FloatCC::NotEqual => test(EqF32, EqF64, IntCC::NotEqual),
            FloatCC::LessThan => test(LtF32, LtF64, IntCC::SignedLessThan),
            FloatCC::LessThanOrEqual => test(LeF32, LeF64, IntCC::SignedLessThanOrEqual),
            FloatCC::GreaterThan => test(GtF32, GtF64, IntCC::SignedGreaterThan),
            FloatCC::GreaterThanOrEqual => test(GeF32, GeF64, IntCC::SignedGreaterThanOrEqual),
            FloatCC::UnorderedOrLessThan => test(GeF32, GeF64, IntCC::SignedLessThan),
            FloatCC::UnorderedOrLessThanOrEqual => test(GtF32, GtF64, IntCC::SignedLessThanOrEqual),
            FloatCC::UnorderedOrGreaterThan => test(LeF32, LeF64, IntCC::SignedGreaterThan),
            FloatCC::UnorderedOrGreaterThanOrEqual => {
                test(LtF32, LtF64, IntCC::SignedGreaterThanOrEqual)
            }
            FloatCC::Unordered => test(UnordF32, UnordF64, IntCC::NotEqual),
            FloatCC::Ordered => test(UnordF32, UnordF64, IntCC::Equal),
            FloatCC::UnorderedOrEqual => {
                let equal = test(EqF32, EqF64, IntCC::Equal);
                let unordered = test(UnordF32, UnordF64, IntCC::NotEqual);
                self.pos.ins().bor(equal, unordered)
            }
            FloatCC::OrderedNotEqual => {
                let not_equal = test(EqF32, EqF64, IntCC::NotEqual);
                let ordered = test(UnordF32, UnordF64, IntCC::Equal);
                self.pos.ins().band(not_equal, ordered)
            }
        }
    }

    /// `fmin` and `fmax`: `cond` is how the result compares to the other operand.
    fn minmax(&mut self, cond: IntCC, x: Value, y: Value) -> Value {
        let ty = self.ty(x);
        let int = without_float(ty);
        let (x, y) = (self.bits(x), self.bits(y));
        // Negative floats are ordered the other way round than integers, which is corrected by
        // inverting all bits but the sign. This also makes -0.0 less than 0.0.
        let x_key = self.integer_key(x);
        let y_key = self.integer_key(y);
        let use_x = self.pos.ins().icmp(cond, x_key, y_key);
        let mut result = self.pos.ins().select(use_x, x, y);
        for operand in [y, x] {
            let magnitude = self.magnitude(operand);
            let is_nan = self.is_nan(ty, magnitude);
            let quiet = self.pos.ins().iconst(int, quiet_bit(ty));
            let nan = self.pos.ins().bor(operand, quiet);
            result = self.pos.ins().select(is_nan, nan, result);
        }
        self.cast(ty, result)
    }

    /// An integer that compares to those of other floats like the floats do.
    fn integer_key(&mut self, bits: Value) -> Value {
        let ty = self.ty(bits);
        let sign = self.pos.ins().sshr_imm_u(bits, i64::from(ty.bits()) - 1);
        let mask = self.pos.ins().ushr_imm_u(sign, 1);
        self.pos.ins().bxor(bits, mask)
    }

    fn from_int(&mut self, signed: bool, x: Value, to: Type) -> Option<Value> {
        let x = match self.ty(x) {
            I8 | I16 if signed => self.pos.ins().sextend(I32, x),
            I8 | I16 => self.pos.ins().uextend(I32, x),
            I32 | I64 => x,
            _ => return None,
        };
        let libcall = match (self.ty(x), to, signed) {
            (I32, F32, true) => LibCall::Sint32ToF32,
            (I32, F32, false) => LibCall::Uint32ToF32,
            (I32, F64, true) => LibCall::Sint32ToF64,
            (I32, F64, false) => LibCall::Uint32ToF64,
            (I64, F32, true) => LibCall::Sint64ToF32,
            (I64, F32, false) => LibCall::Uint64ToF32,
            (I64, F64, true) => LibCall::Sint64ToF64,
            (I64, F64, false) => LibCall::Uint64ToF64,
            _ => return None,
        };
        Some(self.call(libcall, &[x]))
    }

    /// Conversion to an integer, which either saturates or traps for values out of range. The library
    /// functions don't define their result for these.
    fn to_int(&mut self, signed: bool, sat: bool, x: Value, to: Type) -> Option<Value> {
        let from = self.ty(x);
        let wide = if to == I64 { I64 } else { I32 };
        let libcall = match (from, wide, signed) {
            (F32, I32, true) => LibCall::F32ToSint32,
            (F32, I32, false) => LibCall::F32ToUint32,
            (F32, I64, true) => LibCall::F32ToSint64,
            (F32, I64, false) => LibCall::F32ToUint64,
            (F64, I32, true) => LibCall::F64ToSint32,
            (F64, I32, false) => LibCall::F64ToUint32,
            (F64, I64, true) => LibCall::F64ToSint64,
            (F64, I64, false) => LibCall::F64ToUint64,
            _ => return None,
        };
        let int = without_float(from);
        let bits = self.bits(x);
        let magnitude = self.magnitude(bits);
        let is_nan = self.is_nan(from, magnitude);
        if !sat {
            let code = TrapCode::BAD_CONVERSION_TO_INTEGER;
            self.pos.ins().trapnz(is_nan, code);
        }

        // The magnitudes of the first values that are out of range.
        let value_bits = to.bits() - u32::from(signed);
        let positive = pow2(from, value_bits);
        let negative = if signed {
            // `2^n + 1`, or the next float.
            let fraction_bits: u32 = if from == F32 { 23 } else { 52 };
            positive + (1 << fraction_bits.saturating_sub(value_bits))
        } else {
            pow2(from, 0)
        };
        let zero = self.pos.ins().iconst(int, 0);
        let is_negative = self.pos.ins().icmp(IntCC::SignedLessThan, bits, zero);
        let positive = self.pos.ins().iconst(int, positive);
        let negative = self.pos.ins().iconst(int, negative);
        let limit = self.pos.ins().select(is_negative, negative, positive);
        let cond = IntCC::UnsignedGreaterThanOrEqual;
        let out_of_range = self.pos.ins().icmp(cond, magnitude, limit);
        if !sat {
            let code = TrapCode::INTEGER_OVERFLOW;
            self.pos.ins().trapnz(out_of_range, code);
        }

        let mut result = self.call(libcall, &[x]);
        if to != wide {
            result = self.pos.ins().ireduce(to, result);
        }
        if sat {
            let (min, max) = to.bounds(signed);
            let min = self.pos.ins().iconst(to, min as i64);
            let max = self.pos.ins().iconst(to, max as i64);
            let zero = self.pos.ins().iconst(to, 0);
            let limit = self.pos.ins().select(is_negative, min, max);
            let limit = self.pos.ins().select(is_nan, zero, limit);
            result = self.pos.ins().select(out_of_range, limit, result);
        }
        Some(result)
    }
}
