// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The named shared-memory segment the ring buffer lives in, created the way
//! Python's `shared_memory.SharedMemory(name, create=True)` creates it so
//! Python readers attach by the same name: a POSIX shm object on Unix, a named
//! file mapping backed by the paging file on Windows.

pub(crate) use imp::ShmSegment;

#[cfg(unix)]
mod imp {
    use std::fs::File;
    use std::io;
    use std::ops::{Deref, DerefMut};

    use memmap2::MmapMut;
    use rustix::fs::Mode;
    use rustix::shm;

    /// Read-write mapping of a POSIX shm object this process created.
    pub(crate) struct ShmSegment {
        /// Unlinks the segment's name when the writer drops, unless
        /// [`Self::unlink_name`] already did.
        unlink_guard: Option<ShmUnlinkGuard>,
        map: MmapMut,
    }

    impl ShmSegment {
        /// Create the shm object `/{name}` with `size` zeroed bytes, failing if
        /// the name is taken.
        pub(crate) fn create(name: &str, size: usize) -> io::Result<Self> {
            let shm_name = format!("/{name}");
            // Fail without unlinking when the name is taken: the existing segment
            // belongs to another writer.
            let fd = shm::open(
                &shm_name,
                shm::OFlags::CREATE | shm::OFlags::EXCL | shm::OFlags::RDWR,
                Mode::RUSR | Mode::WUSR,
            )?;
            // From here on, the segment is ours: unlink it on failure or drop.
            let unlink_guard = ShmUnlinkGuard(shm_name);

            let file = File::from(fd);
            file.set_len(size as u64)?;
            // SAFETY: other processes only modify the 4-byte reader counts of
            // chunks whose handles were handed out. The writer reads those only
            // atomically through raw pointers (see `reader_count`), never
            // through slices, and every other byte is written only by this
            // process.
            let map = unsafe { MmapMut::map_mut(&file) }?;
            Ok(Self {
                unlink_guard: Some(unlink_guard),
                map,
            })
        }

        /// Remove the segment's name while keeping this mapping.
        pub(crate) fn unlink_name(&mut self) {
            self.unlink_guard.take();
        }

        /// Whether a shm object named `/{name}` exists.
        #[cfg(test)]
        pub(crate) fn name_exists(name: &str) -> bool {
            shm::open(format!("/{name}"), shm::OFlags::RDONLY, Mode::empty()).is_ok()
        }
    }

    impl Deref for ShmSegment {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            &self.map
        }
    }

    impl DerefMut for ShmSegment {
        fn deref_mut(&mut self) -> &mut [u8] {
            &mut self.map
        }
    }

    /// Unlinks the POSIX shm object it names on drop. Existing mappings stay
    /// valid; the memory is released once the last process unmaps it.
    struct ShmUnlinkGuard(String);

    impl Drop for ShmUnlinkGuard {
        fn drop(&mut self) {
            let _ = shm::unlink(&self.0);
        }
    }
}

#[cfg(windows)]
mod imp {
    use std::io;
    use std::ops::{Deref, DerefMut};
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::ptr;

    use windows_sys::Win32::Foundation::{
        ERROR_ALREADY_EXISTS, GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };

    /// Read-write view of a named file mapping backed by the paging file, the
    /// object Python's `SharedMemory` creates on Windows.
    ///
    /// Windows frees the memory once the last handle and view of the mapping
    /// are gone, so a crash cannot leak it. The name lasts while any process
    /// holds a handle; Python readers keep one in their `mmap`.
    pub(crate) struct ShmSegment {
        /// Keeps the name, and with it the segment, until
        /// [`Self::unlink_name`] or drop.
        handle: Option<OwnedHandle>,
        view: MEMORY_MAPPED_VIEW_ADDRESS,
        len: usize,
    }

    // SAFETY: the view is plain memory owned by this value, as in `MmapMut`.
    unsafe impl Send for ShmSegment {}
    // SAFETY: shared references only read the view.
    unsafe impl Sync for ShmSegment {}

    impl ShmSegment {
        /// Create the mapping `name` with `size` zeroed bytes, failing if the
        /// name is taken.
        pub(crate) fn create(name: &str, size: usize) -> io::Result<Self> {
            let wide_name = wide(name);
            let size64 = size as u64;
            // SAFETY: `wide_name` is NUL-terminated and outlives the call; a null
            // security descriptor selects the default one.
            let raw = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    ptr::null(),
                    PAGE_READWRITE,
                    (size64 >> 32) as u32,
                    size64 as u32,
                    wide_name.as_ptr(),
                )
            };
            if raw.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: reads this thread's last error, set by the call above.
            let already_exists = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
            // SAFETY: `raw` is a valid handle that nothing else owns.
            let handle = unsafe { OwnedHandle::from_raw_handle(raw) };
            if already_exists {
                // Dropping our handle leaves the existing segment to its writer.
                // Python raises `FileExistsError(EEXIST, "File exists")` here.
                return Err(io::Error::new(io::ErrorKind::AlreadyExists, "File exists"));
            }

            // SAFETY: maps `size` bytes of the section just created. Other
            // processes only modify the 4-byte reader counts of chunks whose
            // handles were handed out. The writer reads those only atomically
            // through raw pointers (see `reader_count`), never through slices,
            // and every other byte is written only by this process.
            let view =
                unsafe { MapViewOfFile(handle.as_raw_handle(), FILE_MAP_ALL_ACCESS, 0, 0, size) };
            if view.Value.is_null() {
                // Dropping the only handle removes the name and the segment.
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle: Some(handle),
                view,
                len: size,
            })
        }

        /// Drop this process's handle while keeping the view. The name goes
        /// away once no other process holds a handle either.
        pub(crate) fn unlink_name(&mut self) {
            self.handle.take();
        }

        /// Whether a mapping named `name` exists.
        #[cfg(test)]
        pub(crate) fn name_exists(name: &str) -> bool {
            use windows_sys::Win32::System::Memory::{FILE_MAP_READ, OpenFileMappingW};

            let wide_name = wide(name);
            // SAFETY: `wide_name` is NUL-terminated and outlives the call.
            let raw = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide_name.as_ptr()) };
            if raw.is_null() {
                return false;
            }
            // SAFETY: `raw` is a valid handle that nothing else owns.
            drop(unsafe { OwnedHandle::from_raw_handle(raw) });
            true
        }
    }

    impl Deref for ShmSegment {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            // SAFETY: the view maps `len` bytes until drop.
            unsafe { std::slice::from_raw_parts(self.view.Value.cast(), self.len) }
        }
    }

    impl DerefMut for ShmSegment {
        fn deref_mut(&mut self) -> &mut [u8] {
            // SAFETY: the view maps `len` bytes until drop.
            unsafe { std::slice::from_raw_parts_mut(self.view.Value.cast(), self.len) }
        }
    }

    impl Drop for ShmSegment {
        fn drop(&mut self) {
            // SAFETY: the view was mapped in `create` and is unmapped once.
            unsafe { UnmapViewOfFile(self.view) };
        }
    }

    /// `name` as a NUL-terminated UTF-16 string.
    fn wide(name: &str) -> Vec<u16> {
        name.encode_utf16().chain(Some(0)).collect()
    }
}
