//! 64-bit kernels only flush read-only pages for a 32-bit program if they are in
//! the page table. This doesn't fail under QEMU, or when the test is run by a
//! 32-bit kernel that accepts such pages.
#![cfg(all(not(miri), target_arch = "arm", target_os = "linux"))]

use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr;
use wasmtime_internal_jit_icache_coherence::clear_cache;

const LEN: usize = 5 * 4096;

/// Flushes a new mapping that nothing has accessed yet, and a part of one that
/// starts and ends within a page.
fn flush_new_mapping(flags: libc::c_int, fd: libc::c_int) {
    for (offset, len) in [(0, LEN), (100, LEN - 200), (4096, 0)] {
        unsafe {
            let map = libc::mmap(ptr::null_mut(), LEN, libc::PROT_READ, flags, fd, 0);
            assert_ne!(map, libc::MAP_FAILED);
            clear_cache(map.byte_add(offset), len).unwrap();
            assert_eq!(libc::munmap(map, LEN), 0);
        }
    }
}

#[test]
fn read_only_anonymous_memory() {
    flush_new_mapping(libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1);
}

#[test]
fn read_only_file() {
    let file = File::open(std::env::current_exe().unwrap()).unwrap();
    assert!(file.metadata().unwrap().len() > LEN as u64);
    flush_new_mapping(libc::MAP_PRIVATE, file.as_raw_fd());
}
