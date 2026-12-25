//! Unwind information for the Exception Handling ABI for the Arm Architecture
//! (EHABI), which 32-bit Arm uses instead of `.eh_frame`.
//!
//! The `.ARM.exidx` section has an entry of two words for each function: the
//! function's address and either the unwind instructions themselves or the
//! address of an entry in `.ARM.extab`. The unwind instructions describe how to
//! restore the callee-saved registers of the caller, from anywhere in the
//! function's body: they aren't tied to code offsets.
//!
//! See <https://github.com/ARM-software/abi-aa/blob/main/ehabi32/ehabi32.rst>.

use super::UnwindInst;
use crate::machinst::RegClass;
use alloc::vec::Vec;

#[cfg(feature = "enable-serde")]
use serde_derive::{Deserialize, Serialize};

const LR: u8 = 14;

/// "Finish": return to the address in `lr`. Also used as padding.
const FINISH: u8 = 0xb0;

/// The EHABI unwind information of a function.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "enable-serde", derive(Serialize, Deserialize))]
pub struct UnwindInfo {
    instructions: Vec<u8>,
}

impl UnwindInfo {
    /// The unwind instructions, without padding. An implicit "finish" follows.
    pub fn instructions(&self) -> &[u8] {
        &self.instructions
    }

    /// The second word of the function's `.ARM.exidx` entry, if the unwind
    /// instructions fit into it. The personality routine is
    /// `__aeabi_unwind_cpp_pr0`.
    ///
    /// This is only for functions without exception handlers.
    pub fn inline_entry(&self) -> Option<u32> {
        (self.instructions.len() <= 3).then(|| pack(&[0x80], &self.instructions)[0])
    }

    /// The function's entry in `.ARM.extab`, with the personality routine
    /// `__aeabi_unwind_cpp_pr1`.
    ///
    /// This is only for functions without exception handlers.
    pub fn compact_entry(&self) -> Vec<u32> {
        let mut words = pack(&[0x81, 0], &self.instructions);
        words[0] |= additional_words(&words) << 16;
        // The end of the empty list of exception handlers.
        words.push(0);
        words
    }

    /// The part of the function's entry in `.ARM.extab` between the address of
    /// a custom personality routine and the data for that routine.
    pub fn generic_entry(&self) -> Vec<u32> {
        let mut words = pack(&[0], &self.instructions);
        words[0] |= additional_words(&words) << 24;
        words
    }
}

/// Packs `prefix` and `instructions` into words, starting with the most
/// significant byte.
fn pack(prefix: &[u8], instructions: &[u8]) -> Vec<u32> {
    let mut bytes = prefix.to_vec();
    bytes.extend_from_slice(instructions);
    bytes.resize(bytes.len().next_multiple_of(4), FINISH);
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_be_bytes(word.try_into().unwrap()))
        .collect()
}

/// The word count in the first word of an entry, which doesn't include that
/// word itself.
fn additional_words(words: &[u32]) -> u32 {
    let count = words.len() - 1;
    // A prologue has at most two instructions for each callee-saved register.
    u8::try_from(count).unwrap().into()
}

/// Creates the unwind information of a function from the unwind
/// pseudo-instructions in its prologue. `fp` is the number of the frame pointer
/// register, which points at the saved `{fp, lr}`.
pub(crate) fn create_unwind_info_from_insts<T>(insts: &[(T, UnwindInst)], fp: u8) -> UnwindInfo {
    let mut has_frame = false;
    let mut clobbers = 0;
    let mut record_moved = 0;
    // The saved registers and how far below `fp` they are.
    let mut saves = Vec::new();
    for (_, inst) in insts {
        match *inst {
            UnwindInst::DefineNewFrame {
                offset_downward_to_clobbers,
                ..
            } => {
                has_frame = true;
                clobbers = offset_downward_to_clobbers;
            }
            UnwindInst::SaveReg {
                clobber_offset,
                reg,
            } => {
                saves.push((clobbers - clobber_offset, reg.class(), reg.hw_enc() & 0xf));
            }
            UnwindInst::FrameRecordMoved { size } => record_moved = size,
            UnwindInst::PushFrameRegs { .. } | UnwindInst::StackAlloc { .. } => {}
            UnwindInst::RegStackOffset { .. } | UnwindInst::Aarch64SetPointerAuth { .. } => {
                unreachable!("not used by arm32")
            }
        }
    }

    let mut out = Instructions(Vec::new());
    if has_frame {
        // Registers are popped from the lowest address up. The record at `fp`
        // comes last.
        saves.push((0, RegClass::Int, fp));
        saves.sort_unstable_by_key(|&(below_fp, ..)| core::cmp::Reverse(below_fp));

        out.set_vsp(fp);
        let mut vsp = saves[0].0;
        out.sub_vsp(vsp);
        let mut saves = saves.into_iter().peekable();
        while let Some((below_fp, class, first)) = saves.next() {
            out.add_vsp(vsp - below_fp);
            vsp = below_fp;
            match class {
                RegClass::Int => {
                    let mut mask = 1 << first;
                    let mut last = first;
                    vsp = vsp.wrapping_sub(4);
                    while let Some((_, _, reg)) = saves.next_if(|&(next, class, reg)| {
                        next == vsp && class == RegClass::Int && reg > last
                    }) {
                        mask |= 1 << reg;
                        last = reg;
                        vsp = vsp.wrapping_sub(4);
                    }
                    if saves.peek().is_none() {
                        mask |= 1 << LR;
                    }
                    out.pop_gprs(mask);
                }
                RegClass::Float => {
                    let mut count = 1;
                    vsp -= 8;
                    while saves
                        .next_if(|&(next, class, reg)| {
                            next == vsp && class == RegClass::Float && reg == first + count
                        })
                        .is_some()
                    {
                        count += 1;
                        vsp -= 8;
                    }
                    out.pop_dregs(first, count);
                }
                RegClass::Vector => unreachable!("arm32 has no vector registers"),
            }
        }
        out.add_vsp(record_moved);
    } else {
        out.0.push(FINISH);
    }
    UnwindInfo {
        instructions: out.0,
    }
}

/// Encodes unwind instructions. `vsp` is the virtual stack pointer.
struct Instructions(Vec<u8>);

impl Instructions {
    fn set_vsp(&mut self, reg: u8) {
        self.0.push(0x90 | reg);
    }

    fn add_vsp(&mut self, mut size: u32) {
        debug_assert_eq!(size % 4, 0);
        if size > 0x200 {
            self.0.push(0xb2);
            let mut value = (size - 0x204) / 4;
            loop {
                let byte = (value & 0x7f) as u8;
                value >>= 7;
                self.0.push(byte | if value != 0 { 0x80 } else { 0 });
                if value == 0 {
                    return;
                }
            }
        }
        while size > 0 {
            let step = size.min(0x100);
            self.0.push((step / 4 - 1) as u8);
            size -= step;
        }
    }

    fn sub_vsp(&mut self, mut size: u32) {
        debug_assert_eq!(size % 4, 0);
        while size > 0 {
            let step = size.min(0x100);
            self.0.push(0x40 | (step / 4 - 1) as u8);
            size -= step;
        }
    }

    /// Pops the registers in `mask` (bit `n` for `rn`).
    fn pop_gprs(&mut self, mask: u16) {
        if mask & 0xf != 0 {
            self.0.extend([0xb1, (mask & 0xf) as u8]);
        }
        let high = mask >> 4;
        let lr = 1 << (LR - 4);
        // r4 up to at most r11
        let count = (high & 0xff).trailing_ones();
        if count > 0 && high & !lr == (1 << count) - 1 {
            let pop = if high & lr != 0 { 0xa8 } else { 0xa0 };
            self.0.push(pop | (count - 1) as u8);
        } else if high != 0 {
            self.0.extend((0x8000 | high).to_be_bytes());
        }
    }

    fn pop_dregs(&mut self, first: u8, count: u8) {
        if first == 8 {
            self.0.push(0xd0 | (count - 1));
        } else {
            self.0.extend([0xc9, (first << 4) | (count - 1)]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machinst::{RealReg, Reg};
    use alloc::vec;
    use regalloc2::PReg;

    fn r(n: usize) -> RealReg {
        Reg::from(PReg::new(n, RegClass::Int))
            .to_real_reg()
            .unwrap()
    }

    fn d(n: usize) -> RealReg {
        Reg::from(PReg::new(n, RegClass::Float))
            .to_real_reg()
            .unwrap()
    }

    /// `saves` are given with their offset from the start of the clobbers.
    fn instructions(fp: u8, clobbers: u32, saves: &[(u32, RealReg)], moved: u32) -> Vec<u8> {
        let mut insts = vec![(
            0,
            UnwindInst::DefineNewFrame {
                offset_upward_to_caller_sp: 8,
                offset_downward_to_clobbers: clobbers,
            },
        )];
        if moved != 0 {
            insts.push((0, UnwindInst::FrameRecordMoved { size: moved }));
        }
        for &(clobber_offset, reg) in saves {
            insts.push((
                0,
                UnwindInst::SaveReg {
                    clobber_offset,
                    reg,
                },
            ));
        }
        create_unwind_info_from_insts(&insts, fp).instructions
    }

    #[test]
    fn frames() {
        // No frame: the return address is still in lr.
        let none: [(u32, UnwindInst); 0] = [];
        assert_eq!(create_unwind_info_from_insts(&none, 7).instructions, [0xb0]);
        // push {r7, lr}; push {r11, lr}
        assert_eq!(instructions(7, 0, &[], 0), [0x97, 0x84, 0x08]);
        assert_eq!(instructions(11, 0, &[], 0), [0x9b, 0x84, 0x80]);
        // push {r4, r5, r6, r7, lr}, with 4 bytes of padding below
        let saves = [(4, r(4)), (8, r(5)), (12, r(6))];
        assert_eq!(instructions(7, 16, &saves, 0), [0x97, 0x42, 0xab]);
        // push {r5, r7, lr}; push {r8, r9}; vpush {d8, d9}; vpush {d11}
        let saves = [
            (36, r(5)),
            (28, r(8)),
            (32, r(9)),
            (12, d(8)),
            (20, d(9)),
            (4, d(11)),
        ];
        assert_eq!(
            instructions(7, 40, &saves, 0),
            [0x97, 0x48, 0xc9, 0xb0, 0xd1, 0x80, 0x30, 0x84, 0x0a],
        );
        // The {fp, lr} record was moved down by 16 bytes.
        assert_eq!(
            instructions(11, 8, &[(4, r(4))], 16),
            [0x9b, 0x40, 0x84, 0x81, 0x03]
        );
        // Registers that are only saved by the `preserve_all` convention
        let saves = [(0, r(0)), (4, r(3)), (8, r(4)), (12, r(12))];
        assert_eq!(
            instructions(11, 16, &saves, 0),
            [0x9b, 0x43, 0xb1, 0x09, 0x81, 0x01, 0x84, 0x80],
        );
    }

    #[test]
    fn stack_pointer_adjustments() {
        let add = |size| {
            let mut out = Instructions(Vec::new());
            out.add_vsp(size);
            out.0
        };
        assert_eq!(add(0), []);
        assert_eq!(add(4), [0x00]);
        assert_eq!(add(0x100), [0x3f]);
        assert_eq!(add(0x200), [0x3f, 0x3f]);
        assert_eq!(add(0x204), [0xb2, 0x00]);
        assert_eq!(add(0x204 + 4 * 0x80), [0xb2, 0x80, 0x01]);
    }

    #[test]
    fn entries() {
        let info = |instructions: &[u8]| UnwindInfo {
            instructions: instructions.to_vec(),
        };
        let short = info(&[0x97, 0x42, 0xab]);
        assert_eq!(short.inline_entry(), Some(0x809742ab));
        assert_eq!(short.generic_entry(), [0x009742ab]);
        assert_eq!(info(&[0xb0]).inline_entry(), Some(0x80b0b0b0));
        let long = info(&[1, 2, 3, 4, 5]);
        assert_eq!(long.inline_entry(), None);
        assert_eq!(long.compact_entry(), [0x81010102, 0x030405b0, 0]);
        assert_eq!(long.generic_entry(), [0x01010203, 0x0405b0b0]);
    }
}
