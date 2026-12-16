// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Listener sockets inherited from the Python supervisor on Windows, where
//! Python passes inheritable socket handles instead of POSIX descriptors.

use std::io::{Error, Result};
use std::mem::MaybeUninit;
use std::os::windows::io::{FromRawSocket, RawSocket};

use socket2::Socket;
use windows_sys::Win32::Networking::WinSock::{WSADATA, WSAStartup};

/// Take ownership of the inherited socket handle that Python passed by value.
///
/// # Safety
///
/// `handle` must be an open socket handle inherited by this process, adopted
/// only once.
pub unsafe fn adopt(handle: i32) -> Result<Socket> {
    // std initializes Winsock only when it creates a socket itself; an
    // inherited handle needs it before the first call on it.
    let mut data = MaybeUninit::<WSADATA>::uninit();
    // SAFETY: `data` is a valid out pointer; repeated calls only add references.
    let rc = unsafe { WSAStartup(0x0202, data.as_mut_ptr()) };
    if rc != 0 {
        return Err(Error::from_raw_os_error(rc));
    }
    // SAFETY: guaranteed by the caller.
    Ok(unsafe { Socket::from_raw_socket(handle as u32 as RawSocket) })
}
