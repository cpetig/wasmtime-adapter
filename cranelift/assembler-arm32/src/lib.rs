//! A Cranelift-specific assembler for 32-bit Arm.
//!
//! Every instruction *form* (named after the instruction in the Arm
//! Architecture Reference Manual, ARMv7-A/R edition, DDI 0406C) is a struct
//! whose `encode` method writes the machine code for a given instruction set
//! [`Mode`] to a [`CodeSink`]. Only [`Mode::A32`] is implemented so far;
//! [`Mode::T32`] (Thumb-2) panics with `unimplemented!` and is meant to be
//! filled in per instruction.
//!
//! The crate performs no register allocation, label handling or relocation
//! bookkeeping: callers pass already-resolved registers and immediates.

#![no_std]

mod imm;
mod regs;

pub mod bits;
pub mod branch;
pub mod div;
pub mod dp;
pub mod dsp;
pub mod ext;
pub mod mem;
pub mod mov;
pub mod mul;
pub mod parallel;
pub mod sat;
pub mod sync;
pub mod vfp;

pub use imm::{decode_modified_imm, encode_modified_imm};
pub use regs::{Cond, DReg, FReg, Gpr, SReg};

/// The instruction set (encoding) to produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// 32-bit Arm instructions (every instruction is one little-endian word).
    A32,
    /// Thumb-2 instructions (one or two little-endian halfwords).
    T32,
}

/// A destination for encoded instructions.
pub trait CodeSink {
    /// Append a 32-bit word (little-endian) -- an A32 instruction.
    fn put4(&mut self, word: u32);
    /// Append a 16-bit halfword (little-endian) -- a T32 instruction half.
    fn put2(&mut self, half: u16);
}

/// Implemented by every instruction form, for callers that want to encode
/// generically (the inherent `encode` methods are equivalent).
pub trait Encode {
    /// Encode this instruction in the given instruction set mode.
    fn encode<S: CodeSink>(&self, mode: Mode, sink: &mut S);
}

// Define the `encode` plumbing for an instruction form: `encode` dispatches on
// the `Mode`, and the A32 encoder is `$a32(&self) -> u32`.
macro_rules! impl_encode {
    ($ty:ident, $a32:ident) => {
        impl $crate::Encode for $ty {
            fn encode<S: $crate::CodeSink>(&self, mode: $crate::Mode, sink: &mut S) {
                <$ty>::encode(self, mode, sink)
            }
        }

        impl $ty {
            /// Encode this instruction in the given instruction set mode.
            pub fn encode(&self, mode: $crate::Mode, sink: &mut impl $crate::CodeSink) {
                match mode {
                    $crate::Mode::A32 => sink.put4(self.$a32()),
                    $crate::Mode::T32 => {
                        unimplemented!(concat!("T32 encoding of ", stringify!($ty)))
                    }
                }
            }
        }
    };
}
pub(crate) use impl_encode;

/// The "always" condition in the top nibble of an A32 instruction word.
pub(crate) const COND_AL: u32 = 0xe000_0000;

/// A `CodeSink` that records the most recent word; handy for tests and for
/// callers needing the raw encoding of a single A32 instruction.
#[derive(Default, Debug)]
pub struct WordSink {
    /// The last word written with [`CodeSink::put4`].
    pub word: u32,
}

impl CodeSink for WordSink {
    fn put4(&mut self, word: u32) {
        self.word = word;
    }
    fn put2(&mut self, _half: u16) {
        unimplemented!("WordSink only records A32 words")
    }
}

#[cfg(test)]
mod tests;
