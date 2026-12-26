use std::ffi::c_void;
use std::io;
use wasmtime_core::error::Result;

/// See docs on [crate::clear_cache] for a description of what this function is trying to do.
pub(crate) fn clear_cache(ptr: *const c_void, len: usize) -> Result<()> {
    let start = ptr as usize;
    let end = start + len;
    match cacheflush(start, end) {
        Err(e) if e.raw_os_error() == Some(libc::EFAULT) => {}
        result => return Ok(result?),
    }

    // 64-bit kernels run this system call for 32-bit programs with
    // instructions that count as writes when they fault. For a read-only page
    // that isn't in the page table (a file that hasn't been read yet, or a page
    // that has been swapped out) this fails with `EFAULT`, and the rest of the
    // range isn't flushed. So read each page to get it into the page table.
    const PAGE_SIZE: usize = 4096; // the smallest one that Linux supports
    // The page may be swapped out again before it is flushed.
    const MAX_ATTEMPTS: u32 = 100;
    let mut page = start;
    while page < end {
        let next = ((page & !(PAGE_SIZE - 1)) + PAGE_SIZE).min(end);
        let mut attempt = 1;
        loop {
            // SAFETY: the caller passes readable memory.
            unsafe {
                ptr.cast::<u8>().add(page - start).read_volatile();
            }
            match cacheflush(page, next) {
                Err(e) if e.raw_os_error() == Some(libc::EFAULT) && attempt < MAX_ATTEMPTS => {
                    attempt += 1;
                }
                result => {
                    result?;
                    break;
                }
            }
        }
        page = next;
    }
    Ok(())
}

/// The kernel's ARM-private `cacheflush(start, end, flags)` system call. It
/// cleans the data cache and invalidates the instruction cache for the range on
/// all cores.
fn cacheflush(start: usize, end: usize) -> io::Result<()> {
    // `__ARM_NR_BASE + 2`, see `arch/arm/include/uapi/asm/unistd.h` in the Linux
    // kernel.
    const ARM_NR_CACHEFLUSH: libc::c_long = 0x0f_0002;
    match unsafe { libc::syscall(ARM_NR_CACHEFLUSH, start, end, 0) } {
        0 => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}
