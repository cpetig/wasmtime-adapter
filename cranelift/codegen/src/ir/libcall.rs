//! Naming well-known routines in the runtime library.

use crate::{
    ir::{AbiParam, ExternalName, FuncRef, Function, Signature, Type, types},
    isa::CallConv,
};
use core::fmt;
use core::str::FromStr;
#[cfg(feature = "enable-serde")]
use serde_derive::{Deserialize, Serialize};

/// The name of a runtime library routine.
///
/// Runtime library calls are generated for Cranelift IR instructions that don't have an equivalent
/// ISA instruction or an easy macro expansion. A `LibCall` is used as a well-known name to refer to
/// the runtime library routine. This way, Cranelift doesn't have to know about the naming
/// convention in the embedding VM's runtime library.
///
/// This list is likely to grow over time.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "enable-serde", derive(Serialize, Deserialize))]
pub enum LibCall {
    /// probe for stack overflow. These are emitted for functions which need
    /// when the `enable_probestack` setting is true.
    Probestack,
    /// ceil.f32
    CeilF32,
    /// ceil.f64
    CeilF64,
    /// floor.f32
    FloorF32,
    /// floor.f64
    FloorF64,
    /// trunc.f32
    TruncF32,
    /// trunc.f64
    TruncF64,
    /// nearest.f32
    NearestF32,
    /// nearest.f64
    NearestF64,
    /// fma.f32
    FmaF32,
    /// fma.f64
    FmaF64,
    /// Software addition of `f32`
    FaddF32,
    /// Software addition of `f64`
    FaddF64,
    /// Software subtraction of `f32`
    FsubF32,
    /// Software subtraction of `f64`
    FsubF64,
    /// Software multiplication of `f32`
    FmulF32,
    /// Software multiplication of `f64`
    FmulF64,
    /// Software division of `f32`
    FdivF32,
    /// Software division of `f64`
    FdivF64,
    /// sqrt.f32
    SqrtF32,
    /// sqrt.f64
    SqrtF64,
    /// Software comparison of `f32`: zero if the operands are equal
    EqF32,
    /// Software comparison of `f64`: zero if the operands are equal
    EqF64,
    /// Software comparison of `f32`: negative if the first operand is less, and not if one is a NaN
    LtF32,
    /// Software comparison of `f64`: negative if the first operand is less, and not if one is a NaN
    LtF64,
    /// Software comparison of `f32`: zero or negative if the first operand is less or equal, and positive if one is a NaN
    LeF32,
    /// Software comparison of `f64`: zero or negative if the first operand is less or equal, and positive if one is a NaN
    LeF64,
    /// Software comparison of `f32`: positive if the first operand is greater, and not if one is a NaN
    GtF32,
    /// Software comparison of `f64`: positive if the first operand is greater, and not if one is a NaN
    GtF64,
    /// Software comparison of `f32`: zero or positive if the first operand is greater or equal, and negative if one is a NaN
    GeF32,
    /// Software comparison of `f64`: zero or positive if the first operand is greater or equal, and negative if one is a NaN
    GeF64,
    /// Software comparison of `f32`: nonzero if one operand is a NaN
    UnordF32,
    /// Software comparison of `f64`: nonzero if one operand is a NaN
    UnordF64,
    /// Software conversion of `f16` to `f32`
    PromoteF16F32,
    /// Software conversion of `f32` to `f64`
    PromoteF32F64,
    /// Software conversion of `f32` to `f16`
    DemoteF32F16,
    /// Software conversion of `f64` to `f16`
    DemoteF64F16,
    /// Software conversion of `f64` to `f32`
    DemoteF64F32,
    /// Software conversion of `f32` to a signed `i32`, for values in its range
    F32ToSint32,
    /// Software conversion of `f32` to a unsigned `i32`, for values in its range
    F32ToUint32,
    /// Software conversion of `f32` to a signed `i64`, for values in its range
    F32ToSint64,
    /// Software conversion of `f32` to a unsigned `i64`, for values in its range
    F32ToUint64,
    /// Software conversion of `f64` to a signed `i32`, for values in its range
    F64ToSint32,
    /// Software conversion of `f64` to a unsigned `i32`, for values in its range
    F64ToUint32,
    /// Software conversion of `f64` to a signed `i64`, for values in its range
    F64ToSint64,
    /// Software conversion of `f64` to a unsigned `i64`, for values in its range
    F64ToUint64,
    /// Software conversion of a signed `i32` to `f32`
    Sint32ToF32,
    /// Software conversion of a unsigned `i32` to `f32`
    Uint32ToF32,
    /// Software conversion of a signed `i32` to `f64`
    Sint32ToF64,
    /// Software conversion of a unsigned `i32` to `f64`
    Uint32ToF64,
    /// Software conversion of a signed `i64` to `f32`
    Sint64ToF32,
    /// Software conversion of a unsigned `i64` to `f32`
    Uint64ToF32,
    /// Software conversion of a signed `i64` to `f64`
    Sint64ToF64,
    /// Software conversion of a unsigned `i64` to `f64`
    Uint64ToF64,
    /// libc.memcpy
    Memcpy,
    /// libc.memset
    Memset,
    /// libc.memmove
    Memmove,
    /// libc.memcmp
    Memcmp,

    /// Elf __tls_get_addr
    ElfTlsGetAddr,
    /// Elf __tls_get_offset
    ElfTlsGetOffset,

    /// The `pshufb` on x86 when SSSE3 isn't available.
    X86Pshufb,
    // When adding a new variant make sure to add it to `all_libcalls` too.
}

impl fmt::Display for LibCall {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl FromStr for LibCall {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Probestack" => Ok(Self::Probestack),
            "CeilF32" => Ok(Self::CeilF32),
            "CeilF64" => Ok(Self::CeilF64),
            "FloorF32" => Ok(Self::FloorF32),
            "FloorF64" => Ok(Self::FloorF64),
            "TruncF32" => Ok(Self::TruncF32),
            "TruncF64" => Ok(Self::TruncF64),
            "NearestF32" => Ok(Self::NearestF32),
            "NearestF64" => Ok(Self::NearestF64),
            "FmaF32" => Ok(Self::FmaF32),
            "FmaF64" => Ok(Self::FmaF64),
            "FaddF32" => Ok(Self::FaddF32),
            "FaddF64" => Ok(Self::FaddF64),
            "FsubF32" => Ok(Self::FsubF32),
            "FsubF64" => Ok(Self::FsubF64),
            "FmulF32" => Ok(Self::FmulF32),
            "FmulF64" => Ok(Self::FmulF64),
            "FdivF32" => Ok(Self::FdivF32),
            "FdivF64" => Ok(Self::FdivF64),
            "SqrtF32" => Ok(Self::SqrtF32),
            "SqrtF64" => Ok(Self::SqrtF64),
            "EqF32" => Ok(Self::EqF32),
            "EqF64" => Ok(Self::EqF64),
            "LtF32" => Ok(Self::LtF32),
            "LtF64" => Ok(Self::LtF64),
            "LeF32" => Ok(Self::LeF32),
            "LeF64" => Ok(Self::LeF64),
            "GtF32" => Ok(Self::GtF32),
            "GtF64" => Ok(Self::GtF64),
            "GeF32" => Ok(Self::GeF32),
            "GeF64" => Ok(Self::GeF64),
            "UnordF32" => Ok(Self::UnordF32),
            "UnordF64" => Ok(Self::UnordF64),
            "PromoteF16F32" => Ok(Self::PromoteF16F32),
            "PromoteF32F64" => Ok(Self::PromoteF32F64),
            "DemoteF32F16" => Ok(Self::DemoteF32F16),
            "DemoteF64F16" => Ok(Self::DemoteF64F16),
            "DemoteF64F32" => Ok(Self::DemoteF64F32),
            "F32ToSint32" => Ok(Self::F32ToSint32),
            "F32ToUint32" => Ok(Self::F32ToUint32),
            "F32ToSint64" => Ok(Self::F32ToSint64),
            "F32ToUint64" => Ok(Self::F32ToUint64),
            "F64ToSint32" => Ok(Self::F64ToSint32),
            "F64ToUint32" => Ok(Self::F64ToUint32),
            "F64ToSint64" => Ok(Self::F64ToSint64),
            "F64ToUint64" => Ok(Self::F64ToUint64),
            "Sint32ToF32" => Ok(Self::Sint32ToF32),
            "Uint32ToF32" => Ok(Self::Uint32ToF32),
            "Sint32ToF64" => Ok(Self::Sint32ToF64),
            "Uint32ToF64" => Ok(Self::Uint32ToF64),
            "Sint64ToF32" => Ok(Self::Sint64ToF32),
            "Uint64ToF32" => Ok(Self::Uint64ToF32),
            "Sint64ToF64" => Ok(Self::Sint64ToF64),
            "Uint64ToF64" => Ok(Self::Uint64ToF64),
            "Memcpy" => Ok(Self::Memcpy),
            "Memset" => Ok(Self::Memset),
            "Memmove" => Ok(Self::Memmove),
            "Memcmp" => Ok(Self::Memcmp),

            "ElfTlsGetAddr" => Ok(Self::ElfTlsGetAddr),
            "ElfTlsGetOffset" => Ok(Self::ElfTlsGetOffset),

            "X86Pshufb" => Ok(Self::X86Pshufb),
            _ => Err(()),
        }
    }
}

impl LibCall {
    /// Get a list of all known `LibCall`'s.
    pub fn all_libcalls() -> &'static [LibCall] {
        use LibCall::*;
        &[
            Probestack,
            CeilF32,
            CeilF64,
            FloorF32,
            FloorF64,
            TruncF32,
            TruncF64,
            NearestF32,
            NearestF64,
            FmaF32,
            FmaF64,
            FaddF32,
            FaddF64,
            FsubF32,
            FsubF64,
            FmulF32,
            FmulF64,
            FdivF32,
            FdivF64,
            SqrtF32,
            SqrtF64,
            EqF32,
            EqF64,
            LtF32,
            LtF64,
            LeF32,
            LeF64,
            GtF32,
            GtF64,
            GeF32,
            GeF64,
            UnordF32,
            UnordF64,
            PromoteF16F32,
            PromoteF32F64,
            DemoteF32F16,
            DemoteF64F16,
            DemoteF64F32,
            F32ToSint32,
            F32ToUint32,
            F32ToSint64,
            F32ToUint64,
            F64ToSint32,
            F64ToUint32,
            F64ToSint64,
            F64ToUint64,
            Sint32ToF32,
            Uint32ToF32,
            Sint32ToF64,
            Uint32ToF64,
            Sint64ToF32,
            Uint64ToF32,
            Sint64ToF64,
            Uint64ToF64,
            Memcpy,
            Memset,
            Memmove,
            Memcmp,
            ElfTlsGetAddr,
            ElfTlsGetOffset,
            X86Pshufb,
        ]
    }

    /// Get a [Signature] for the function targeted by this [LibCall].
    pub fn signature(&self, call_conv: CallConv, pointer_type: Type) -> Signature {
        use types::*;
        let mut sig = Signature::new(call_conv);

        match self {
            LibCall::CeilF32 | LibCall::FloorF32 | LibCall::TruncF32 | LibCall::NearestF32 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::TruncF64 | LibCall::FloorF64 | LibCall::CeilF64 | LibCall::NearestF64 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::FmaF32 | LibCall::FmaF64 => {
                let ty = if *self == LibCall::FmaF32 { F32 } else { F64 };

                sig.params.push(AbiParam::new(ty));
                sig.params.push(AbiParam::new(ty));
                sig.params.push(AbiParam::new(ty));
                sig.returns.push(AbiParam::new(ty));
            }
            LibCall::FaddF32
            | LibCall::FsubF32
            | LibCall::FmulF32
            | LibCall::FdivF32 => {
                sig.params.push(AbiParam::new(F32));
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::FaddF64
            | LibCall::FsubF64
            | LibCall::FmulF64
            | LibCall::FdivF64 => {
                sig.params.push(AbiParam::new(F64));
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::SqrtF32 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::SqrtF64 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::EqF32
            | LibCall::LtF32
            | LibCall::LeF32
            | LibCall::GtF32
            | LibCall::GeF32
            | LibCall::UnordF32 => {
                sig.params.push(AbiParam::new(F32));
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(I32));
            }
            LibCall::EqF64
            | LibCall::LtF64
            | LibCall::LeF64
            | LibCall::GtF64
            | LibCall::GeF64
            | LibCall::UnordF64 => {
                sig.params.push(AbiParam::new(F64));
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(I32));
            }
            LibCall::PromoteF16F32 => {
                sig.params.push(AbiParam::new(F16));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::PromoteF32F64 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::DemoteF32F16 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(F16));
            }
            LibCall::DemoteF64F16 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(F16));
            }
            LibCall::DemoteF64F32 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::F32ToSint32
            | LibCall::F32ToUint32 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(I32));
            }
            LibCall::F32ToSint64
            | LibCall::F32ToUint64 => {
                sig.params.push(AbiParam::new(F32));
                sig.returns.push(AbiParam::new(I64));
            }
            LibCall::F64ToSint32
            | LibCall::F64ToUint32 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(I32));
            }
            LibCall::F64ToSint64
            | LibCall::F64ToUint64 => {
                sig.params.push(AbiParam::new(F64));
                sig.returns.push(AbiParam::new(I64));
            }
            LibCall::Sint32ToF32
            | LibCall::Uint32ToF32 => {
                sig.params.push(AbiParam::new(I32));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::Sint32ToF64
            | LibCall::Uint32ToF64 => {
                sig.params.push(AbiParam::new(I32));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::Sint64ToF32
            | LibCall::Uint64ToF32 => {
                sig.params.push(AbiParam::new(I64));
                sig.returns.push(AbiParam::new(F32));
            }
            LibCall::Sint64ToF64
            | LibCall::Uint64ToF64 => {
                sig.params.push(AbiParam::new(I64));
                sig.returns.push(AbiParam::new(F64));
            }
            LibCall::Memcpy | LibCall::Memmove => {
                // void* memcpy(void *dest, const void *src, size_t count);
                // void* memmove(void* dest, const void* src, size_t count);
                sig.params.push(AbiParam::new(pointer_type));
                sig.params.push(AbiParam::new(pointer_type));
                sig.params.push(AbiParam::new(pointer_type));
                sig.returns.push(AbiParam::new(pointer_type));
            }
            LibCall::Memset => {
                // void *memset(void *dest, int ch, size_t count);
                sig.params.push(AbiParam::new(pointer_type));
                sig.params.push(AbiParam::new(I32));
                sig.params.push(AbiParam::new(pointer_type));
                sig.returns.push(AbiParam::new(pointer_type));
            }
            LibCall::Memcmp => {
                // void* memcpy(void *dest, const void *src, size_t count);
                sig.params.push(AbiParam::new(pointer_type));
                sig.params.push(AbiParam::new(pointer_type));
                sig.params.push(AbiParam::new(pointer_type));
                sig.returns.push(AbiParam::new(I32))
            }

            LibCall::Probestack | LibCall::ElfTlsGetAddr | LibCall::ElfTlsGetOffset => {
                unimplemented!()
            }
            LibCall::X86Pshufb => {
                sig.params.push(AbiParam::new(I8X16));
                sig.params.push(AbiParam::new(I8X16));
                sig.returns.push(AbiParam::new(I8X16));
            }
        }

        sig
    }
}

/// Get a function reference for the probestack function in `func`.
///
/// If there is an existing reference, use it, otherwise make a new one.
pub fn get_probestack_funcref(func: &mut Function) -> Option<FuncRef> {
    find_funcref(LibCall::Probestack, func)
}

/// Get the existing function reference for `libcall` in `func` if it exists.
fn find_funcref(libcall: LibCall, func: &Function) -> Option<FuncRef> {
    // We're assuming that all libcall function decls are at the end.
    // If we get this wrong, worst case we'll have duplicate libcall decls which is harmless.
    for (fref, func_data) in func.dfg.ext_funcs.iter().rev() {
        match func_data.name {
            ExternalName::LibCall(lc) => {
                if lc == libcall {
                    return Some(fref);
                }
            }
            _ => break,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn display() {
        assert_eq!(LibCall::CeilF32.to_string(), "CeilF32");
        assert_eq!(LibCall::NearestF64.to_string(), "NearestF64");
    }

    #[test]
    fn parsing() {
        assert_eq!("FloorF32".parse(), Ok(LibCall::FloorF32));
    }

    #[test]
    fn all_libcalls_to_from_string() {
        for &libcall in LibCall::all_libcalls() {
            assert_eq!(libcall.to_string().parse(), Ok(libcall));
        }
    }
}
