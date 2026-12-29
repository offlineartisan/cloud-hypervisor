// Copyright © 2026 Contributors to the Cloud Hypervisor project
//
// SPDX-License-Identifier: Apache-2.0
//

//! Sparse and reflink file-copy helpers shared between snapshot/restore
//! paths (the `MemoryManager` snapshot writer and the offload daemon). Holes
//! are detected via `lseek(SEEK_DATA)`/`lseek(SEEK_HOLE)` and left as holes in
//! the destination, with a dense fallback when the source filesystem does
//! not support sparse-seek.

use std::fs::File;
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd};
use std::os::unix::fs::FileExt;

/// Find the next populated (data) extent in `[cursor, end)` of `fd`,
/// driven by `lseek(SEEK_DATA)` / `lseek(SEEK_HOLE)`. Returns
/// `Ok(Some((offset, len)))` for the next data extent within the window,
/// or `Ok(None)` if there is no more data. Returns `Err` if the fd or
/// filesystem does not support `SEEK_HOLE` (e.g. hugetlbfs) or for any
/// other I/O error. Callers should treat a first-call error as "fall
/// back to the dense path".
pub fn next_data_extent(
    fd: BorrowedFd<'_>,
    cursor: u64,
    end: u64,
) -> io::Result<Option<(u64, u64)>> {
    let raw = fd.as_raw_fd();
    // SAFETY: BorrowedFd guarantees the fd is valid for the lifetime of
    // the borrow; lseek does not consume or close it.
    let data_off = unsafe { libc::lseek(raw, cursor as i64, libc::SEEK_DATA) };
    if data_off < 0 {
        let e = io::Error::last_os_error();
        // ENXIO from SEEK_DATA means there is no more data at or after
        // cursor. Any other error means the filesystem does not support
        // SEEK_HOLE; the caller falls back to the dense path.
        return if e.raw_os_error() == Some(libc::ENXIO) {
            Ok(None)
        } else {
            Err(e)
        };
    }
    let data_off = data_off as u64;
    if data_off >= end {
        return Ok(None);
    }
    // SAFETY: same as above.
    let hole_off = unsafe { libc::lseek(raw, data_off as i64, libc::SEEK_HOLE) };
    if hole_off < 0 {
        return Err(io::Error::last_os_error());
    }
    let hole_off = (hole_off as u64).min(end);
    Ok(Some((data_off, hole_off - data_off)))
}

const COPY_CHUNK_SIZE: usize = 1 << 20;

/// Copy `len` bytes from `src` at `src_offset` to `dst` at `dst_offset` using
/// Linux `copy_file_range(2)`. Returns the number of bytes copied before
/// either finishing (`== len`) or hitting a condition where the caller should
/// finish the remaining tail via the userspace buffer (`< len`). Fatal I/O
/// errors (such as `ENOSPC`, `EIO`, or `EBADF`) are returned immediately.
fn copy_range_kernel(
    src: &File,
    src_offset: u64,
    dst: &File,
    dst_offset: u64,
    len: u64,
) -> io::Result<u64> {
    let (Ok(mut off_in), Ok(mut off_out)) = (
        libc::off64_t::try_from(src_offset),
        libc::off64_t::try_from(dst_offset),
    ) else {
        return Ok(0);
    };

    let src_fd = src.as_raw_fd();
    let dst_fd = dst.as_raw_fd();
    let mut copied = 0u64;

    while copied < len {
        let to_copy = usize::try_from(len - copied).unwrap_or(usize::MAX);
        // SAFETY: `src` and `dst` are valid open file descriptors for the
        // duration of the borrows, and `off_in`/`off_out` point to valid
        // initialized `off64_t` values.
        let n =
            unsafe { libc::copy_file_range(src_fd, &mut off_in, dst_fd, &mut off_out, to_copy, 0) };
        if n < 0 {
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(
                    libc::EXDEV | libc::ENOSYS | libc::EOPNOTSUPP | libc::EINVAL | libc::EPERM,
                ) => return Ok(copied),
                _ => return Err(err),
            }
        }
        if n == 0 {
            // Either genuine premature EOF or a special filesystem where
            // copy_file_range reports 0; let the buffered fallback read or
            // surface UnexpectedEof.
            return Ok(copied);
        }
        copied += n as u64;
    }

    Ok(copied)
}

/// Copy `len` bytes from `src` at `src_offset` to `dst` at `dst_offset`
/// through a reusable userspace bounce buffer allocated lazily up to
/// `COPY_CHUNK_SIZE`.
fn copy_range_buffered(
    src: &File,
    src_offset: u64,
    dst: &File,
    dst_offset: u64,
    len: u64,
    buf: &mut Vec<u8>,
) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    let want = usize::try_from(len)
        .unwrap_or(COPY_CHUNK_SIZE)
        .min(COPY_CHUNK_SIZE);
    if buf.len() < want {
        buf.resize(want, 0);
    }

    let mut done = 0u64;
    while done < len {
        let this = usize::try_from(len - done)
            .unwrap_or(COPY_CHUNK_SIZE)
            .min(COPY_CHUNK_SIZE);
        let slice = &mut buf[..this];
        let read = match src.read_at(slice, src_offset + done) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "read_at returned 0 before end of range",
                ));
            }
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        dst.write_all_at(&slice[..read], dst_offset + done)?;
        done += read as u64;
    }

    Ok(())
}

/// Copy `[src_offset, src_offset+len)` of `src` to `dst` at `dst_offset`,
/// writing only the populated extents so `dst` keeps its holes. `dst` must
/// already be sized (e.g. via `set_len`). Each extent is copied via
/// `copy_file_range(2)` when supported, falling back to a lazily allocated
/// userspace buffer otherwise. Returns `Ok(true)` if the region was written
/// sparsely, or `Ok(false)` if `SEEK_HOLE` is unsupported on the source fd
/// (caller should fall back to a dense copy).
pub fn write_region_sparse(
    src: &File,
    src_offset: u64,
    dst: &File,
    dst_offset: u64,
    len: u64,
) -> io::Result<bool> {
    let src_fd = src.as_fd();
    let end = src_offset
        .checked_add(len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
    dst_offset
        .checked_add(len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;

    // First call to next_data_extent doubles as a SEEK_HOLE-support probe:
    // a non-ENXIO error means the filesystem doesn't support sparse-seek;
    // tell the caller to use the dense path instead.
    let mut next = match next_data_extent(src_fd, src_offset, end) {
        Ok(opt) => opt,
        Err(_) => return Ok(false),
    };

    let mut use_copy_file_range = true;
    let mut buf = Vec::new();

    while let Some((data_off, ext_len)) = next {
        debug_assert!(data_off >= src_offset);
        let in_region = data_off
            .checked_sub(src_offset)
            .expect("extent precedes src_offset");
        let dst_off = dst_offset + in_region;

        let copied = if use_copy_file_range {
            let n = copy_range_kernel(src, data_off, dst, dst_off, ext_len)?;
            if n < ext_len {
                use_copy_file_range = false;
            }
            n
        } else {
            0
        };

        if copied < ext_len {
            copy_range_buffered(
                src,
                data_off + copied,
                dst,
                dst_off + copied,
                ext_len - copied,
                &mut buf,
            )?;
        }

        // Subsequent next_data_extent failures are real I/O errors, not
        // unsupported-FS, since the first probe succeeded.
        next = next_data_extent(src_fd, data_off + ext_len, end)?;
    }
    Ok(true)
}

/// Copy `[src_offset, src_offset+len)` of `src` to `dst` at `dst_offset`,
/// keeping `dst` sparse when the source filesystem supports `SEEK_HOLE` and
/// falling back to a dense copy otherwise (e.g. hugetlbfs). `dst` must
/// already be sized (e.g. via `set_len`). This is the sparse-or-dense wrapper
/// shared by all file-to-file copy consumers (e.g. the offload daemon).
pub fn copy_region(
    src: &File,
    src_offset: u64,
    dst: &File,
    dst_offset: u64,
    len: u64,
) -> io::Result<()> {
    if write_region_sparse(src, src_offset, dst, dst_offset, len)? {
        return Ok(());
    }
    if len == 0 {
        return Ok(());
    }
    // Dense fallback: source filesystem lacks SEEK_HOLE (e.g. hugetlbfs).
    let copied = copy_range_kernel(src, src_offset, dst, dst_offset, len)?;
    if copied < len {
        let mut buf = Vec::new();
        copy_range_buffered(
            src,
            src_offset + copied,
            dst,
            dst_offset + copied,
            len - copied,
            &mut buf,
        )?;
    }
    Ok(())
}

/// Make the first `len` bytes of `dst` share the extents of the first `len`
/// bytes of `src` (`FICLONERANGE`). Fails unless both files are on one
/// filesystem that supports reflink.
pub fn clone_file_range(src: &File, dst: &File, len: u64) -> io::Result<()> {
    let range = libc::file_clone_range {
        src_fd: src.as_raw_fd().into(),
        src_offset: 0,
        src_length: len,
        dest_offset: 0,
    };
    // SAFETY: both fds are valid for the borrows and `range` outlives the
    // call; FICLONERANGE only reads them.
    let ret = unsafe { libc::ioctl(dst.as_raw_fd(), libc::FICLONERANGE as _, &range) };
    if ret < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{Seek, SeekFrom, Write};
    use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd};
    use std::os::unix::fs::FileExt;
    use std::{assert_matches, fs, io};

    use vm_allocator::page_size::get_page_size;

    use super::{
        COPY_CHUNK_SIZE, clone_file_range, copy_range_buffered, copy_range_kernel, copy_region,
        next_data_extent, write_region_sparse,
    };

    fn make_memfd(size: u64) -> fs::File {
        // SAFETY: memfd_create is a self-contained syscall; we own the
        // returned fd.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_create, c"sparse-test".as_ptr(), 0u32) };
        assert!(fd >= 0, "memfd_create failed");
        // SAFETY: memfd_create returned a valid fd that we now own; wrap it
        // in File so it is closed on drop.
        let f = unsafe { fs::File::from_raw_fd(fd as i32) };
        f.set_len(size).unwrap();
        f
    }

    fn collect_extents(fd: BorrowedFd<'_>, start: u64, end: u64) -> io::Result<Vec<(u64, u64)>> {
        let mut out = Vec::new();
        let mut cursor = start;
        while let Some((off, len)) = next_data_extent(fd, cursor, end)? {
            out.push((off, len));
            cursor = off + len;
        }
        Ok(out)
    }

    /// Punch an explicit hole into `f`. Tests use this instead of relying on
    /// "didn't write here" to mean "is a hole": modern shmem/tmpfs may
    /// allocate a multi-page folio on the first write and report the whole
    /// folio as data, so per-page hole tracking after a partial write is
    /// not portable. `fallocate(PUNCH_HOLE)` is the explicit "deallocate
    /// these pages" syscall and is honored on every Linux filesystem we
    /// run tests on (tmpfs, ext4, xfs, btrfs).
    fn punch_hole(f: &fs::File, off: u64, len: u64) {
        // SAFETY: FFI call; f is a valid open fd for the duration of the
        // call.
        let r = unsafe {
            libc::fallocate(
                f.as_raw_fd(),
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                off as libc::off_t,
                len as libc::off_t,
            )
        };
        assert_eq!(
            r,
            0,
            "fallocate PUNCH_HOLE off={off} len={len}: {}",
            io::Error::last_os_error(),
        );
    }

    /// Build a file with a deterministic sparse layout: write each `(off,
    /// len, byte)` data extent, then punch every gap into a real hole.
    /// The resulting `SEEK_DATA`/`SEEK_HOLE` extents match `data` exactly,
    /// regardless of folio/THP allocation policy on the backing FS.
    fn sparse_layout(f: &fs::File, total: u64, data: &[(u64, u64, u8)]) {
        f.set_len(total).unwrap();
        for &(off, len, byte) in data {
            f.write_all_at(&vec![byte; len as usize], off).unwrap();
        }
        let mut sorted: Vec<(u64, u64)> = data.iter().map(|&(o, l, _)| (o, l)).collect();
        sorted.sort_unstable();
        let mut cursor = 0u64;
        for (off, len) in sorted {
            assert!(off >= cursor, "overlapping data extents");
            if off > cursor {
                punch_hole(f, cursor, off - cursor);
            }
            cursor = off + len;
        }
        if cursor < total {
            punch_hole(f, cursor, total - cursor);
        }
    }

    #[test]
    fn empty_memfd_has_no_data_extents() {
        let f = make_memfd(4096 * 16);
        let extents = collect_extents(f.as_fd(), 0, 4096 * 16).unwrap();
        assert!(extents.is_empty(), "got {extents:?}");
    }

    #[test]
    fn written_pages_show_as_data_extents() {
        let page_size = get_page_size();
        let f = make_memfd(0);
        sparse_layout(
            &f,
            page_size * 16,
            &[
                (page_size * 2, page_size, 0xAB),
                (page_size * 5, page_size * 2, 0xCD),
            ],
        );
        let extents = collect_extents(f.as_fd(), 0, page_size * 16).unwrap();
        assert_eq!(
            extents,
            vec![(page_size * 2, page_size), (page_size * 5, page_size * 2)]
        );
    }

    #[test]
    fn enumeration_respects_window() {
        let f = make_memfd(4096 * 16);
        // Fully populate the file, then leave it as one big data extent.
        f.write_all_at(&vec![0xEEu8; 4096 * 16], 0).unwrap();
        let extents = collect_extents(f.as_fd(), 4096 * 4, 4096 * 8).unwrap();
        assert_eq!(extents, vec![(4096 * 4, 4096 * 4)]);
    }

    #[test]
    fn dense_file_yields_single_extent() {
        let mut tmp = tempfile::NamedTempFile::new().unwrap();
        tmp.write_all(&vec![0xEEu8; 4096 * 8]).unwrap();
        let f = tmp.reopen().unwrap();
        let extents = collect_extents(f.as_fd(), 0, 4096 * 8).unwrap();
        assert_eq!(extents, vec![(0, 4096 * 8)]);
    }

    #[test]
    fn sparse_file_yields_extents_at_written_positions() {
        let page_size = get_page_size();
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let f = tmp.reopen().unwrap();
        sparse_layout(&f, page_size * 16, &[(page_size * 4, page_size * 2, 0x55)]);
        let extents = collect_extents(f.as_fd(), 0, page_size * 16).unwrap();
        assert_eq!(extents, vec![(page_size * 4, page_size * 2)]);
    }

    #[test]
    fn single_extent_at_zero_offset() {
        let page_size = get_page_size();
        let src = make_memfd(0);
        sparse_layout(
            &src,
            page_size * 16,
            &[(page_size * 3, page_size * 2, 0x42)],
        );

        // Pre-fill dst with a sentinel byte so we can verify that
        // write_region_sparse only wrote where the source had data: any
        // byte outside the source-data extent must remain the sentinel.
        // This is FS-independent (does not depend on whether the dst
        // filesystem reports holes after a partial write).
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = tmp.reopen().unwrap();
        dst.write_all_at(&vec![0xFE; (page_size * 16) as usize], 0)
            .unwrap();

        let used = write_region_sparse(&src, 0, &dst, 0, page_size * 16).unwrap();
        assert!(used);

        let buf = fs::read(tmp.path()).unwrap();
        assert!(buf[..(page_size * 3) as usize].iter().all(|&b| b == 0xFE));
        assert!(
            buf[(page_size * 3) as usize..(page_size * 5) as usize]
                .iter()
                .all(|&b| b == 0x42)
        );
        assert!(buf[(page_size * 5) as usize..].iter().all(|&b| b == 0xFE));
    }

    #[test]
    fn two_regions_in_same_destination_file_at_dst_offset() {
        let src_a = make_memfd(0);
        sparse_layout(&src_a, 4096 * 16, &[(4096, 4096 * 2, 0xAA)]);
        let src_b = make_memfd(0);
        sparse_layout(&src_b, 4096 * 16, &[(4096 * 5, 4096 * 3, 0xBB)]);

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = tmp.reopen().unwrap();
        sparse_layout(&dst, 4096 * 32, &[]);

        let _ = write_region_sparse(&src_a, 0, &dst, 0, 4096 * 16).unwrap();
        let _ = write_region_sparse(&src_b, 0, &dst, 4096 * 16, 4096 * 16).unwrap();

        let buf = fs::read(tmp.path()).unwrap();
        assert!(buf[..4096].iter().all(|&b| b == 0));
        assert!(buf[4096..4096 * 3].iter().all(|&b| b == 0xAA));
        assert!(buf[4096 * 3..4096 * 16].iter().all(|&b| b == 0));
        assert!(buf[4096 * 16..4096 * 21].iter().all(|&b| b == 0));
        assert!(buf[4096 * 21..4096 * 24].iter().all(|&b| b == 0xBB));
        assert!(buf[4096 * 24..].iter().all(|&b| b == 0));
    }

    #[test]
    fn extent_at_non_zero_src_offset() {
        let src = make_memfd(0);
        sparse_layout(&src, 4096 * 32, &[(4096 * 20, 4096 * 2, 0x77)]);

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = tmp.reopen().unwrap();
        sparse_layout(&dst, 4096 * 16, &[]);

        let used = write_region_sparse(&src, 4096 * 16, &dst, 0, 4096 * 16).unwrap();
        assert!(used);

        let buf = fs::read(tmp.path()).unwrap();
        assert!(buf[..4096 * 4].iter().all(|&b| b == 0));
        assert!(buf[4096 * 4..4096 * 6].iter().all(|&b| b == 0x77));
        assert!(buf[4096 * 6..].iter().all(|&b| b == 0));
    }

    /// Round-trip: write two regions sparsely into a snapshot file, then
    /// read them back using the same next_data_extent + read_at pattern
    /// that fill_saved_regions uses. Verifies the restore path recovers
    /// the original content including holes.
    #[test]
    fn round_trip_sparse_write_then_read() {
        let src_a = make_memfd(0);
        sparse_layout(&src_a, 4096 * 16, &[(4096 * 2, 4096 * 3, 0xAA)]);

        let src_b = make_memfd(0);
        sparse_layout(&src_b, 4096 * 16, &[(4096 * 10, 4096 * 4, 0xBB)]);

        let tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = tmp.reopen().unwrap();
        let total = 4096u64 * 32;
        sparse_layout(&dst, total, &[]);

        write_region_sparse(&src_a, 0, &dst, 0, 4096 * 16).unwrap();
        write_region_sparse(&src_b, 0, &dst, 4096 * 16, 4096 * 16).unwrap();

        // Read back using next_data_extent + read_at, mirroring
        // fill_saved_regions's sparse restore path.
        let snap = tmp.reopen().unwrap();
        let regions: Vec<(u64, u64)> = vec![(0, 4096 * 16), (4096 * 16, 4096 * 16)];
        let mut restored = vec![0u8; total as usize];

        for &(file_cursor, region_len) in &regions {
            let end = file_cursor + region_len;
            let mut cursor = file_cursor;
            while let Some((data_off, ext_len)) =
                next_data_extent(snap.as_fd(), cursor, end).unwrap()
            {
                let in_region = (data_off - file_cursor) as usize;
                let dst_start = file_cursor as usize + in_region;
                snap.read_at(
                    &mut restored[dst_start..dst_start + ext_len as usize],
                    data_off,
                )
                .unwrap();
                cursor = data_off + ext_len;
            }
        }

        // Verify content matches a dense read.
        let dense = fs::read(tmp.path()).unwrap();
        assert_eq!(restored, dense);

        // Verify the actual data landed in the right places.
        assert!(restored[..4096 * 2].iter().all(|&b| b == 0));
        assert!(restored[4096 * 2..4096 * 5].iter().all(|&b| b == 0xAA));
        assert!(restored[4096 * 5..4096 * 26].iter().all(|&b| b == 0));
        assert!(restored[4096 * 26..4096 * 30].iter().all(|&b| b == 0xBB));
        assert!(restored[4096 * 30..].iter().all(|&b| b == 0));
    }

    #[test]
    fn clone_file_range_copies_content_where_reflink_exists() {
        let mut src = tempfile::tempfile().unwrap();
        src.write_all(&[0xab; 8192]).unwrap();
        let dst = tempfile::tempfile().unwrap();
        match clone_file_range(&src, &dst, 4096) {
            Ok(()) => {
                assert_eq!(dst.metadata().unwrap().len(), 4096);
                let mut got = [0u8; 4096];
                dst.read_exact_at(&mut got, 0).unwrap();
                assert_eq!(got, [0xab; 4096]);
            }
            Err(e) => assert_matches!(
                e.raw_os_error(),
                Some(libc::EOPNOTSUPP | libc::EXDEV | libc::EINVAL),
                "unexpected clone error: {e}"
            ),
        }
    }

    #[test]
    fn write_region_sparse_same_fs_preserves_holes_and_dst_cursor() {
        let page_size = get_page_size();
        let src_tmp = tempfile::NamedTempFile::new().unwrap();
        let src = src_tmp.reopen().unwrap();
        sparse_layout(
            &src,
            page_size * 16,
            &[
                (page_size * 2, page_size * 2, 0x3A),
                (page_size * 9, page_size * 3, 0x7C),
            ],
        );

        let dst_tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = dst_tmp.reopen().unwrap();
        dst.write_all_at(&vec![0xFE; (page_size * 16) as usize], 0)
            .unwrap();
        let mut dst_cursor = dst.try_clone().unwrap();
        dst_cursor.seek(SeekFrom::Start(137)).unwrap();

        let used = write_region_sparse(&src, 0, &dst, 0, page_size * 16).unwrap();
        assert!(used);
        assert_eq!(dst_cursor.stream_position().unwrap(), 137);

        let buf = fs::read(dst_tmp.path()).unwrap();
        let p = page_size as usize;
        assert!(buf[..p * 2].iter().all(|&b| b == 0xFE));
        assert!(buf[p * 2..p * 4].iter().all(|&b| b == 0x3A));
        assert!(buf[p * 4..p * 9].iter().all(|&b| b == 0xFE));
        assert!(buf[p * 9..p * 12].iter().all(|&b| b == 0x7C));
        assert!(buf[p * 12..].iter().all(|&b| b == 0xFE));
    }

    #[test]
    fn write_region_sparse_empty_and_zero_len_leave_dst_untouched() {
        let page_size = get_page_size();
        let empty = make_memfd(page_size * 8);
        let dst_tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = dst_tmp.reopen().unwrap();
        dst.write_all_at(&vec![0xED; (page_size * 8) as usize], 0)
            .unwrap();

        assert!(write_region_sparse(&empty, 0, &dst, 0, page_size * 8).unwrap());
        assert!(fs::read(dst_tmp.path()).unwrap().iter().all(|&b| b == 0xED));

        let populated = make_memfd(page_size * 4);
        populated
            .write_all_at(&vec![0x11; (page_size * 4) as usize], 0)
            .unwrap();
        assert!(write_region_sparse(&populated, page_size, &dst, page_size, 0).unwrap());
        assert!(fs::read(dst_tmp.path()).unwrap().iter().all(|&b| b == 0xED));
    }

    #[test]
    fn write_region_sparse_multi_chunk_same_fs_and_cross_fs() {
        let page_size = get_page_size();
        let ext_len = (COPY_CHUNK_SIZE as u64) * 2 + page_size;
        let total = ext_len + page_size * 2;
        let pattern: Vec<u8> = (0..ext_len as usize)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8)
            .collect();

        // Cross-FS (memfd -> tempfile): exercises buffered multi-chunk fallback.
        let src_memfd = make_memfd(total);
        src_memfd.write_all_at(&pattern, page_size).unwrap();
        punch_hole(&src_memfd, 0, page_size);
        punch_hole(&src_memfd, page_size + ext_len, page_size);

        let dst_cross = tempfile::NamedTempFile::new().unwrap();
        let dst_f = dst_cross.reopen().unwrap();
        dst_f.write_all_at(&vec![0xFE; total as usize], 0).unwrap();
        assert!(write_region_sparse(&src_memfd, 0, &dst_f, 0, total).unwrap());
        let got_cross = fs::read(dst_cross.path()).unwrap();
        assert!(got_cross[..page_size as usize].iter().all(|&b| b == 0xFE));
        assert_eq!(
            &got_cross[page_size as usize..(page_size + ext_len) as usize],
            pattern.as_slice()
        );
        assert!(
            got_cross[(page_size + ext_len) as usize..]
                .iter()
                .all(|&b| b == 0xFE)
        );

        // Same-FS (tempfile -> tempfile): exercises copy_file_range path.
        let src_file_tmp = tempfile::NamedTempFile::new().unwrap();
        let src_file = src_file_tmp.reopen().unwrap();
        src_file.set_len(total).unwrap();
        src_file.write_all_at(&pattern, page_size).unwrap();
        punch_hole(&src_file, 0, page_size);
        punch_hole(&src_file, page_size + ext_len, page_size);

        let dst_same = tempfile::NamedTempFile::new().unwrap();
        let dst_same_f = dst_same.reopen().unwrap();
        dst_same_f
            .write_all_at(&vec![0xFE; total as usize], 0)
            .unwrap();
        assert!(write_region_sparse(&src_file, 0, &dst_same_f, 0, total).unwrap());
        assert_eq!(fs::read(dst_same.path()).unwrap(), got_cross);
    }

    #[test]
    fn write_region_sparse_unaligned_and_same_file_overlap_fallback() {
        let page_size = get_page_size();
        let total = page_size * 4;
        let data: Vec<u8> = (0..total as usize).map(|i| (i % 251) as u8).collect();

        // Unaligned offsets on same-FS files.
        let src_tmp = tempfile::NamedTempFile::new().unwrap();
        let src = src_tmp.reopen().unwrap();
        src.write_all_at(&data, 0).unwrap();
        let dst_tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = dst_tmp.reopen().unwrap();
        dst.write_all_at(&vec![0xCC; total as usize], 0).unwrap();

        let src_off = 137u64;
        let dst_off = 291u64;
        let len = page_size + 513;
        assert!(write_region_sparse(&src, src_off, &dst, dst_off, len).unwrap());
        let got = fs::read(dst_tmp.path()).unwrap();
        assert!(got[..dst_off as usize].iter().all(|&b| b == 0xCC));
        assert_eq!(
            &got[dst_off as usize..(dst_off + len) as usize],
            &data[src_off as usize..(src_off + len) as usize]
        );
        assert!(got[(dst_off + len) as usize..].iter().all(|&b| b == 0xCC));

        // Same-file overlapping forward copy: copy_file_range returns EINVAL,
        // forcing fallback to the buffered copy path.
        let overlap_tmp = tempfile::NamedTempFile::new().unwrap();
        let overlap = overlap_tmp.reopen().unwrap();
        overlap.write_all_at(&data, 0).unwrap();
        assert!(write_region_sparse(&overlap, page_size, &overlap, 0, page_size * 2).unwrap());
        let after = fs::read(overlap_tmp.path()).unwrap();
        assert_eq!(
            &after[..(page_size * 2) as usize],
            &data[page_size as usize..(page_size * 3) as usize]
        );
    }

    #[test]
    fn write_region_sparse_rejects_range_overflow() {
        let src = make_memfd(4096);
        let dst = make_memfd(4096);

        let err = write_region_sparse(&src, u64::MAX, &dst, 0, 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let err = write_region_sparse(&src, 0, &dst, u64::MAX, 1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn copy_region_sparse_dense_and_zero_len() {
        let page_size = get_page_size();
        let total = page_size * 8;
        let src_tmp = tempfile::NamedTempFile::new().unwrap();
        let src = src_tmp.reopen().unwrap();
        sparse_layout(&src, total, &[(page_size * 2, page_size * 3, 0x5B)]);

        // Cross-FS copy_region (tempfile -> memfd, offload restore shape).
        let dst_memfd = make_memfd(total);
        copy_region(&src, 0, &dst_memfd, 0, total).unwrap();
        let mut got = vec![0u8; total as usize];
        dst_memfd.read_exact_at(&mut got, 0).unwrap();
        assert!(got[..(page_size * 2) as usize].iter().all(|&b| b == 0));
        assert!(
            got[(page_size * 2) as usize..(page_size * 5) as usize]
                .iter()
                .all(|&b| b == 0x5B)
        );
        assert!(got[(page_size * 5) as usize..].iter().all(|&b| b == 0));

        // Zero-length copy_region leaves destination intact.
        copy_region(&src, 0, &dst_memfd, 0, 0).unwrap();
        let mut got_after = vec![0u8; total as usize];
        dst_memfd.read_exact_at(&mut got_after, 0).unwrap();
        assert_eq!(got, got_after);

        // Dense fallback path: /proc/version does not support SEEK_HOLE
        // (returns EINVAL), so write_region_sparse returns Ok(false) and
        // copy_region exercises its dense fallback branch.
        let proc_version = fs::File::open("/proc/version").unwrap();
        let dense_dst_tmp = tempfile::NamedTempFile::new().unwrap();
        let dense_dst = dense_dst_tmp.reopen().unwrap();
        dense_dst.write_all_at(&[0x99; 16], 0).unwrap();
        copy_region(&proc_version, 0, &dense_dst, 0, 5).unwrap();
        let dense_got = fs::read(dense_dst_tmp.path()).unwrap();
        assert_eq!(&dense_got[..5], b"Linux");
        assert!(dense_got[5..].iter().all(|&b| b == 0x99));

        // Zero-length on non-SEEK_HOLE fd hits the dense `len == 0` early exit.
        copy_region(&proc_version, 0, &dense_dst, 5, 0).unwrap();
        let dense_after = fs::read(dense_dst_tmp.path()).unwrap();
        assert_eq!(dense_after, dense_got);
    }

    #[test]
    fn copy_range_helpers_fallback_and_error_semantics() {
        let src_tmp = tempfile::NamedTempFile::new().unwrap();
        let src = src_tmp.reopen().unwrap();
        src.write_all_at(&[0x42; 8192], 0).unwrap();

        // Overlapping ranges in the same file make copy_file_range return
        // EINVAL, which must translate into Ok(0) (fallback) rather than Err.
        assert_eq!(copy_range_kernel(&src, 0, &src, 4096, 4096).unwrap(), 4096);
        assert_eq!(copy_range_kernel(&src, 0, &src, 2048, 4096).unwrap(), 0);

        // Offsets exceeding i64::MAX must trigger Ok(0) fallback cleanly.
        let dst_tmp = tempfile::NamedTempFile::new().unwrap();
        let dst = dst_tmp.reopen().unwrap();
        assert_eq!(copy_range_kernel(&src, u64::MAX, &dst, 0, 4096).unwrap(), 0);

        // Premature EOF in copy_range_kernel returns partial progress (< len)
        // so the buffered fallback surfaces UnexpectedEof.
        let short_src = make_memfd(1024);
        short_src.write_all_at(&[0x11; 1024], 0).unwrap();
        let dst_memfd = make_memfd(4096);
        assert_eq!(
            copy_range_kernel(&short_src, 0, &dst_memfd, 0, 4096).unwrap(),
            1024
        );
        let mut buf = Vec::new();
        let err =
            copy_range_buffered(&short_src, 1024, &dst_memfd, 1024, 3072, &mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        // Read-only destination causes EBADF, which must propagate as Err.
        let ro_dst = fs::File::open(dst_tmp.path()).unwrap();
        let err = copy_range_kernel(&src, 0, &ro_dst, 0, 4096).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    }
}
