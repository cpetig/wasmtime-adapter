//! Top-level lib.rs for `cranelift_module`.

#![deny(missing_docs)]
#![no_std]

#[cfg(not(feature = "std"))]
#[macro_use]
extern crate alloc as std;
#[cfg(feature = "std")]
#[macro_use]
extern crate std;

#[cfg(not(feature = "std"))]
use hashbrown::{HashMap, hash_map};
use std::borrow::ToOwned;
use std::boxed::Box;
#[cfg(feature = "std")]
use std::collections::{HashMap, hash_map};
use std::string::String;

use cranelift_codegen::ir;

mod data_context;
mod module;
mod traps;

pub use crate::data_context::{DataDescription, Init};
pub use crate::module::{
    DataDeclaration, DataId, FuncId, FuncOrDataId, FunctionDeclaration, Linkage, Module,
    ModuleDeclarations, ModuleError, ModuleReloc, ModuleRelocTarget, ModuleResult,
};
pub use crate::traps::TrapSite;

/// Version number of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default names for [ir::LibCall]s. A function by this name is imported into the object as
/// part of the translation of a [ir::ExternalName::LibCall] variant.
pub fn default_libcall_names() -> Box<dyn Fn(ir::LibCall) -> String + Send + Sync> {
    Box::new(move |libcall| match libcall {
        ir::LibCall::Probestack => "__cranelift_probestack".to_owned(),
        ir::LibCall::CeilF32 => "ceilf".to_owned(),
        ir::LibCall::CeilF64 => "ceil".to_owned(),
        ir::LibCall::FloorF32 => "floorf".to_owned(),
        ir::LibCall::FloorF64 => "floor".to_owned(),
        ir::LibCall::TruncF32 => "truncf".to_owned(),
        ir::LibCall::TruncF64 => "trunc".to_owned(),
        ir::LibCall::NearestF32 => "nearbyintf".to_owned(),
        ir::LibCall::NearestF64 => "nearbyint".to_owned(),
        ir::LibCall::FmaF32 => "fmaf".to_owned(),
        ir::LibCall::FmaF64 => "fma".to_owned(),
        // The names in the runtime library of GCC, LLVM and Rust.
        ir::LibCall::FaddF32 => "__addsf3".to_owned(),
        ir::LibCall::FaddF64 => "__adddf3".to_owned(),
        ir::LibCall::FsubF32 => "__subsf3".to_owned(),
        ir::LibCall::FsubF64 => "__subdf3".to_owned(),
        ir::LibCall::FmulF32 => "__mulsf3".to_owned(),
        ir::LibCall::FmulF64 => "__muldf3".to_owned(),
        ir::LibCall::FdivF32 => "__divsf3".to_owned(),
        ir::LibCall::FdivF64 => "__divdf3".to_owned(),
        ir::LibCall::SqrtF32 => "sqrtf".to_owned(),
        ir::LibCall::SqrtF64 => "sqrt".to_owned(),
        ir::LibCall::EqF32 => "__eqsf2".to_owned(),
        ir::LibCall::EqF64 => "__eqdf2".to_owned(),
        ir::LibCall::LtF32 => "__ltsf2".to_owned(),
        ir::LibCall::LtF64 => "__ltdf2".to_owned(),
        ir::LibCall::LeF32 => "__lesf2".to_owned(),
        ir::LibCall::LeF64 => "__ledf2".to_owned(),
        ir::LibCall::GtF32 => "__gtsf2".to_owned(),
        ir::LibCall::GtF64 => "__gtdf2".to_owned(),
        ir::LibCall::GeF32 => "__gesf2".to_owned(),
        ir::LibCall::GeF64 => "__gedf2".to_owned(),
        ir::LibCall::UnordF32 => "__unordsf2".to_owned(),
        ir::LibCall::UnordF64 => "__unorddf2".to_owned(),
        ir::LibCall::PromoteF16F32 => "__extendhfsf2".to_owned(),
        ir::LibCall::PromoteF32F64 => "__extendsfdf2".to_owned(),
        ir::LibCall::DemoteF32F16 => "__truncsfhf2".to_owned(),
        ir::LibCall::DemoteF64F16 => "__truncdfhf2".to_owned(),
        ir::LibCall::DemoteF64F32 => "__truncdfsf2".to_owned(),
        ir::LibCall::F32ToSint32 => "__fixsfsi".to_owned(),
        ir::LibCall::F32ToUint32 => "__fixunssfsi".to_owned(),
        ir::LibCall::F32ToSint64 => "__fixsfdi".to_owned(),
        ir::LibCall::F32ToUint64 => "__fixunssfdi".to_owned(),
        ir::LibCall::F64ToSint32 => "__fixdfsi".to_owned(),
        ir::LibCall::F64ToUint32 => "__fixunsdfsi".to_owned(),
        ir::LibCall::F64ToSint64 => "__fixdfdi".to_owned(),
        ir::LibCall::F64ToUint64 => "__fixunsdfdi".to_owned(),
        ir::LibCall::Sint32ToF32 => "__floatsisf".to_owned(),
        ir::LibCall::Uint32ToF32 => "__floatunsisf".to_owned(),
        ir::LibCall::Sint32ToF64 => "__floatsidf".to_owned(),
        ir::LibCall::Uint32ToF64 => "__floatunsidf".to_owned(),
        ir::LibCall::Sint64ToF32 => "__floatdisf".to_owned(),
        ir::LibCall::Uint64ToF32 => "__floatundisf".to_owned(),
        ir::LibCall::Sint64ToF64 => "__floatdidf".to_owned(),
        ir::LibCall::Uint64ToF64 => "__floatundidf".to_owned(),
        ir::LibCall::Memcpy => "memcpy".to_owned(),
        ir::LibCall::Memset => "memset".to_owned(),
        ir::LibCall::Memmove => "memmove".to_owned(),
        ir::LibCall::Memcmp => "memcmp".to_owned(),

        ir::LibCall::ElfTlsGetAddr => "__tls_get_addr".to_owned(),
        ir::LibCall::ElfTlsGetOffset => "__tls_get_offset".to_owned(),
        ir::LibCall::X86Pshufb => "__cranelift_x86_pshufb".to_owned(),
    })
}
