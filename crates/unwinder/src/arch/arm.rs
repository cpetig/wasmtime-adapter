//! 32-bit Arm-specific definitions of architecture-specific functions in
//! Wasmtime.
//!
//! Cranelift's arm32 backend sets up frames with `push {fp, lr}; mov fp, sp`,
//! with `fp` being `r11` in A32 and `r7` in Thumb-2 code.

#[inline]
pub fn get_stack_pointer() -> usize {
    let stack_pointer: usize;
    unsafe {
        core::arch::asm!(
            "mov {}, sp",
            out(reg) stack_pointer,
            options(nostack, nomem),
        );
    }
    stack_pointer
}

// The frame record of a function is the saved `fp` at the location `fp`
// points to, followed by the saved return address (`lr` on entry).
//
// In Thumb mode a return address has bit 0 set (it is an interworking
// address), which is not part of the PC used for exception-table and
// return-address lookups, so it is always cleared.
pub unsafe fn get_next_older_pc_from_fp(fp: usize) -> usize {
    unsafe { *(fp as *mut usize).offset(1) & !1 }
}

/// Resume at `pc` (which has bit 0 set if the handler is Thumb code, which
/// `bx` then switches to), with the given stack and frame pointers and the two
/// payload values in `r0` and `r1`.
pub unsafe fn resume_to_exception_handler(
    pc: usize,
    sp: usize,
    fp: usize,
    payload1: usize,
    payload2: usize,
) -> ! {
    unsafe {
        // The frame pointer cannot be an operand of inline asm, so it is written
        // by name in the template. Set the one of Thumb code (`r7`) and the one
        // of A32 code (`r11`): the handler expects no other register to be
        // preserved.
        core::arch::asm!(
            "mov sp, r2",
            "mov r7, r3",
            "mov r11, r3",
            "bx r4",
            in("r0") payload1,
            in("r1") payload2,
            in("r2") sp,
            in("r3") fp,
            in("r4") pc,
            options(nostack, nomem, noreturn),
        );
    }
}

// The current frame pointer points to the next older frame pointer.
pub const NEXT_OLDER_FP_FROM_FP_OFFSET: usize = 0;

// SP of the caller is FP in the callee plus the size of the saved FP/LR pair.
pub const NEXT_OLDER_SP_FROM_FP_OFFSET: usize = 8;

pub fn assert_fp_is_aligned(fp: usize) {
    // Cranelift keeps the stack 8-byte aligned (as AAPCS requires at public
    // interfaces) and pushes `{fp, lr}` at the top of its frame, so frame
    // pointers are 8-byte aligned.
    assert_eq!(fp % 8, 0, "stack frame pointer not 8-byte aligned");
}
