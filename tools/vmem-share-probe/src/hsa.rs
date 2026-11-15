//! Safe wrappers over the bindgen'd HSA calls M needs.
//!
//! Ownership model:
//! - [`Runtime`] is `hsa_init` .. `hsa_shut_down`. Everything below borrows it (`'rt`), so the
//!   compiler refuses to shut the runtime down while a handle, export or buffer is alive.
//! - [`VmemHandle`] owns one physical allocation (`hsa_amd_vmem_handle_create`); `Drop` releases
//!   it. It is neither `Copy` nor `Clone` (the raw `hsa_amd_vmem_alloc_handle_t` bindgen makes is
//!   `Copy`, which is exactly how a double release happens in C).
//! - An export is a plain `OwnedFd` (a dma-buf): closing it is `Drop`. The fd and the handle are
//!   independent references to the memory (the probe shows the memory lives while either the
//!   handle or any importer's mapping does).

#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code)]

pub mod sys {
    include!(concat!(env!("OUT_DIR"), "/hsa_sys.rs"));
}

use std::ffi::{c_void, CStr};
use std::fmt;
use std::marker::PhantomData;
use std::os::fd::{FromRawFd, OwnedFd};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Error {
    pub status: sys::hsa_status_t,
    pub what: &'static str,
}
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s: *const std::os::raw::c_char = std::ptr::null();
        // SAFETY: hsa_status_string writes a pointer to a static string or fails.
        let msg = unsafe {
            if sys::hsa_status_string(self.status, &mut s) == sys::hsa_status_t::HSA_STATUS_SUCCESS && !s.is_null() {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            } else {
                "?".into()
            }
        };
        write!(f, "{} -> {} ({:#x})", self.what, msg.trim(), self.status.0)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn ck(status: sys::hsa_status_t, what: &'static str) -> Result<()> {
    if status == sys::hsa_status_t::HSA_STATUS_SUCCESS { Ok(()) } else { Err(Error { status, what }) }
}

/// `hsa_init` .. `hsa_shut_down`. Not `Send`/`Sync` on purpose: one owner thread in the probe.
pub struct Runtime {
    _not_send: PhantomData<*const ()>,
}
impl Runtime {
    pub fn init() -> Result<Self> {
        // SAFETY: no preconditions; reference counted by ROCr.
        ck(unsafe { sys::hsa_init() }, "hsa_init")?;
        Ok(Runtime { _not_send: PhantomData })
    }
    /// The first GPU agent and its coarse-grained global (VRAM) pool.
    pub fn first_gpu(&self) -> Result<Gpu<'_>> {
        let mut agent: Option<sys::hsa_agent_t> = None;
        extern "C" fn on_agent(a: sys::hsa_agent_t, data: *mut c_void) -> sys::hsa_status_t {
            // SAFETY: data is the &mut Option<hsa_agent_t> passed below, alive for the call.
            let out = unsafe { &mut *(data as *mut Option<sys::hsa_agent_t>) };
            let mut t = sys::hsa_device_type_t(0);
            // SAFETY: HSA_AGENT_INFO_DEVICE writes an hsa_device_type_t (a u32 enum).
            let st = unsafe { sys::hsa_agent_get_info(a, sys::hsa_agent_info_t::HSA_AGENT_INFO_DEVICE, &mut t as *mut _ as *mut c_void) };
            if st == sys::hsa_status_t::HSA_STATUS_SUCCESS && t == sys::hsa_device_type_t::HSA_DEVICE_TYPE_GPU && out.is_none() {
                *out = Some(a);
            }
            sys::hsa_status_t::HSA_STATUS_SUCCESS
        }
        // SAFETY: the callback only touches `agent` through `data` during the call.
        ck(unsafe { sys::hsa_iterate_agents(Some(on_agent), &mut agent as *mut _ as *mut c_void) }, "hsa_iterate_agents")?;
        let agent = agent.ok_or(Error { status: sys::hsa_status_t::HSA_STATUS_ERROR_INVALID_AGENT, what: "no GPU agent" })?;

        let mut pool: Option<sys::hsa_amd_memory_pool_t> = None;
        extern "C" fn on_pool(p: sys::hsa_amd_memory_pool_t, data: *mut c_void) -> sys::hsa_status_t {
            // SAFETY: as above.
            let out = unsafe { &mut *(data as *mut Option<sys::hsa_amd_memory_pool_t>) };
            let mut seg = sys::hsa_amd_segment_t(0);
            let mut flags: u32 = 0;
            // SAFETY: SEGMENT writes an hsa_amd_segment_t, GLOBAL_FLAGS a u32.
            unsafe {
                sys::hsa_amd_memory_pool_get_info(p, sys::hsa_amd_memory_pool_info_t::HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &mut seg as *mut _ as *mut c_void);
                sys::hsa_amd_memory_pool_get_info(p, sys::hsa_amd_memory_pool_info_t::HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &mut flags as *mut _ as *mut c_void);
            }
            let coarse = sys::hsa_amd_memory_pool_global_flag_t::HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED.0;
            if seg == sys::hsa_amd_segment_t::HSA_AMD_SEGMENT_GLOBAL && flags & coarse != 0 && out.is_none() {
                *out = Some(p);
            }
            sys::hsa_status_t::HSA_STATUS_SUCCESS
        }
        // SAFETY: as above.
        ck(unsafe { sys::hsa_amd_agent_iterate_memory_pools(agent, Some(on_pool), &mut pool as *mut _ as *mut c_void) }, "hsa_amd_agent_iterate_memory_pools")?;
        let pool = pool.ok_or(Error { status: sys::hsa_status_t::HSA_STATUS_ERROR_INVALID_ARGUMENT, what: "no VRAM pool" })?;
        Ok(Gpu { agent, vram: pool, _rt: PhantomData })
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: every borrower ('rt) is gone, the borrow checker saw to that.
        unsafe { sys::hsa_shut_down() };
    }
}

#[derive(Clone, Copy)]
pub struct Gpu<'rt> {
    agent: sys::hsa_agent_t,
    vram: sys::hsa_amd_memory_pool_t,
    _rt: PhantomData<&'rt Runtime>,
}
impl<'rt> Gpu<'rt> {
    /// VRAM allocation granule (2 MiB here).
    pub fn granule(&self) -> Result<usize> {
        let mut g: usize = 0;
        // SAFETY: RUNTIME_ALLOC_GRANULE writes a size_t.
        ck(unsafe { sys::hsa_amd_memory_pool_get_info(self.vram, sys::hsa_amd_memory_pool_info_t::HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &mut g as *mut _ as *mut c_void) }, "pool_get_info(granule)")?;
        Ok(g)
    }
    /// One physical VRAM allocation, not mapped anywhere in this process.
    pub fn vmem_create(&self, bytes: usize) -> Result<VmemHandle<'rt>> {
        let mut h = sys::hsa_amd_vmem_alloc_handle_t { handle: 0 };
        // SAFETY: plain out-parameter.
        ck(unsafe { sys::hsa_amd_vmem_handle_create(self.vram, bytes, sys::hsa_amd_memory_type_t::MEMORY_TYPE_NONE, 0, &mut h) }, "hsa_amd_vmem_handle_create")?;
        Ok(VmemHandle { raw: h, bytes, _rt: PhantomData })
    }
    /// An ordinary pool allocation, mapped for the GPU (freed on drop).
    pub fn pool_alloc(&self, bytes: usize) -> Result<PoolBuffer<'rt>> {
        let mut p: *mut c_void = std::ptr::null_mut();
        // SAFETY: out-parameter; on success p is a live allocation we own.
        ck(unsafe { sys::hsa_amd_memory_pool_allocate(self.vram, bytes, 0, &mut p) }, "hsa_amd_memory_pool_allocate")?;
        let buf = PoolBuffer { ptr: p, bytes, _rt: PhantomData };
        // SAFETY: p is our allocation; one agent.
        ck(unsafe { sys::hsa_amd_agents_allow_access(1, &self.agent, std::ptr::null(), p) }, "hsa_amd_agents_allow_access")?;
        Ok(buf)
    }
    /// The Stage 5 workaround for the unmap TLB defect: allocate, map and free a 2 MiB ordinary
    /// buffer. It only helps the process that did the unmap (see the probe's release test), so M,
    /// which never maps, has no use for it; it is here to measure that.
    pub fn flush_by_map(&self) -> Result<()> {
        drop(self.pool_alloc(2 << 20)?);
        Ok(())
    }
}

pub struct VmemHandle<'rt> {
    raw: sys::hsa_amd_vmem_alloc_handle_t,
    bytes: usize,
    _rt: PhantomData<&'rt Runtime>,
}
impl VmemHandle<'_> {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// A dma-buf fd for this allocation, CLOEXEC (a child gets it only by SCM_RIGHTS).
    pub fn export(&self) -> Result<OwnedFd> {
        let mut fd: i32 = -1;
        // SAFETY: out-parameter; on success fd is a new descriptor we own.
        ck(unsafe { sys::hsa_amd_vmem_export_shareable_handle(&mut fd, self.raw, 0) }, "hsa_amd_vmem_export_shareable_handle")?;
        // SAFETY: fd is valid and owned by nobody else.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        // ROCr does not say whether the fd is CLOEXEC; make it so.
        // SAFETY: valid fd.
        unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&fd), libc::F_SETFD, libc::FD_CLOEXEC) };
        Ok(fd)
    }
}
impl Drop for VmemHandle<'_> {
    fn drop(&mut self) {
        // SAFETY: we own exactly one reference; Drop runs once.
        let st = unsafe { sys::hsa_amd_vmem_handle_release(self.raw) };
        if st != sys::hsa_status_t::HSA_STATUS_SUCCESS {
            eprintln!("{}", Error { status: st, what: "hsa_amd_vmem_handle_release" });
        }
    }
}

pub struct PoolBuffer<'rt> {
    ptr: *mut c_void,
    bytes: usize,
    _rt: PhantomData<&'rt Runtime>,
}
impl PoolBuffer<'_> {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// `hsa_amd_portable_export_dmabuf` of the whole buffer: (fd, offset).
    pub fn export_dmabuf(&self) -> Result<(OwnedFd, u64)> {
        let mut fd: i32 = -1;
        let mut off: u64 = 0;
        // SAFETY: the range is our allocation.
        ck(unsafe { sys::hsa_amd_portable_export_dmabuf(self.ptr, self.bytes, &mut fd, &mut off) }, "hsa_amd_portable_export_dmabuf")?;
        // SAFETY: new fd we own.
        let fd = unsafe { OwnedFd::from_raw_fd(fd) };
        unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&fd), libc::F_SETFD, libc::FD_CLOEXEC) };
        Ok((fd, off))
    }
}
impl Drop for PoolBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: our allocation, freed once.
        let st = unsafe { sys::hsa_amd_memory_pool_free(self.ptr) };
        if st != sys::hsa_status_t::HSA_STATUS_SUCCESS {
            eprintln!("{}", Error { status: st, what: "hsa_amd_memory_pool_free" });
        }
    }
}
