//! Phase 3e: VRAM blocks the manager owns (docs/MANAGER.md §12). With `vram-blocks = on`, a worker
//! started with --mem-vram-blocks backs its weights pool with blocks made here
//! (`hsa_amd_vmem_handle_create`), handed over as dma-buf descriptors
//! (`hsa_amd_vmem_export_shareable_handle`, a fresh descriptor each hand-off, closed after) and
//! imported by the worker. A block outlives the worker, so a restart of the same layout finds its
//! weights on the card. The manager creates no queue and runs no kernel: its HSA context costs no
//! VRAM. HSA is loaded with dlopen only when the option is on, and every call runs on one thread.
//!
//! The rules the probe set (VMEM_SHARING_PROBE.md): a worker unmaps and flushes in its own process
//! before it reports blocks dropped (UNMAPPED); only then are they released here; release is
//! refcounted by the driver, so a block still mapped elsewhere keeps its pages.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CString};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::mpsc;
use std::time::Instant;

type Status = u32;
const OK: Status = 0;
#[repr(C)]
#[derive(Clone, Copy)]
struct Handle64 {
    handle: u64,
}

struct Lib {
    init: unsafe extern "C" fn() -> Status,
    iterate_agents: unsafe extern "C" fn(extern "C" fn(Handle64, *mut c_void) -> Status, *mut c_void) -> Status,
    agent_get_info: unsafe extern "C" fn(Handle64, u32, *mut c_void) -> Status,
    iterate_pools: unsafe extern "C" fn(Handle64, extern "C" fn(Handle64, *mut c_void) -> Status, *mut c_void) -> Status,
    pool_get_info: unsafe extern "C" fn(Handle64, u32, *mut c_void) -> Status,
    handle_create: unsafe extern "C" fn(Handle64, usize, u32, u64, *mut Handle64) -> Status,
    export: unsafe extern "C" fn(*mut i32, Handle64, u64) -> Status,
    release: unsafe extern "C" fn(Handle64) -> Status,
}

unsafe fn sym<T>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("{name} is not in libhsa-runtime64"));
    }
    Ok(std::mem::transmute_copy(&p))
}

impl Lib {
    fn load() -> Result<Lib, String> {
        let paths = ["libhsa-runtime64.so.1", "/opt/rocm/core-10.0/lib/libhsa-runtime64.so.1", "/opt/rocm/lib/libhsa-runtime64.so.1"];
        let mut h = std::ptr::null_mut();
        for p in paths {
            let c = CString::new(p).unwrap();
            h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                break;
            }
        }
        if h.is_null() {
            return Err("libhsa-runtime64 not found".into());
        }
        unsafe {
            Ok(Lib {
                init: sym(h, "hsa_init")?,
                iterate_agents: sym(h, "hsa_iterate_agents")?,
                agent_get_info: sym(h, "hsa_agent_get_info")?,
                iterate_pools: sym(h, "hsa_amd_agent_iterate_memory_pools")?,
                pool_get_info: sym(h, "hsa_amd_memory_pool_get_info")?,
                handle_create: sym(h, "hsa_amd_vmem_handle_create")?,
                export: sym(h, "hsa_amd_vmem_export_shareable_handle")?,
                release: sym(h, "hsa_amd_vmem_handle_release")?,
            })
        }
    }
}

enum Cmd {
    Create(u64, mpsc::Sender<Result<u64, String>>),
    Export(u64, mpsc::Sender<Result<OwnedFd, String>>),
    Release(u64),
}

/// The HSA thread: the first GPU's coarse-grained VRAM pool.
pub struct Hsa {
    tx: mpsc::Sender<Cmd>,
    pub granule: u64,
}

impl Hsa {
    pub fn start() -> Result<Hsa, String> {
        let (tx, rx) = mpsc::channel::<Cmd>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<u64, String>>();
        std::thread::Builder::new()
            .name("hsa".into())
            .spawn(move || {
                let setup = || -> Result<(Lib, Handle64, u64), String> {
                    let lib = Lib::load()?;
                    if unsafe { (lib.init)() } != OK {
                        return Err("hsa_init failed".into());
                    }
                    struct Find<'a> {
                        lib: &'a Lib,
                        agent: Option<Handle64>,
                        pool: Option<Handle64>,
                    }
                    extern "C" fn on_agent(a: Handle64, d: *mut c_void) -> Status {
                        let f = unsafe { &mut *(d as *mut Find) };
                        let mut t: u32 = 0;
                        // HSA_AGENT_INFO_DEVICE = 17; HSA_DEVICE_TYPE_GPU = 1.
                        if unsafe { (f.lib.agent_get_info)(a, 17, &mut t as *mut _ as *mut c_void) } == OK && t == 1 && f.agent.is_none() {
                            f.agent = Some(a);
                        }
                        OK
                    }
                    extern "C" fn on_pool(p: Handle64, d: *mut c_void) -> Status {
                        let f = unsafe { &mut *(d as *mut Find) };
                        let (mut seg, mut flags): (u32, u32) = (99, 0);
                        // POOL_INFO_SEGMENT = 0 (GLOBAL = 0); POOL_INFO_GLOBAL_FLAGS = 1 (COARSE_GRAINED = 4).
                        unsafe {
                            (f.lib.pool_get_info)(p, 0, &mut seg as *mut _ as *mut c_void);
                            (f.lib.pool_get_info)(p, 1, &mut flags as *mut _ as *mut c_void);
                        }
                        if seg == 0 && flags & 4 != 0 && f.pool.is_none() {
                            f.pool = Some(p);
                        }
                        OK
                    }
                    let mut f = Find { lib: &lib, agent: None, pool: None };
                    unsafe { (lib.iterate_agents)(on_agent, &mut f as *mut _ as *mut c_void) };
                    let agent = f.agent.ok_or("no GPU agent")?;
                    unsafe { (lib.iterate_pools)(agent, on_pool, &mut f as *mut _ as *mut c_void) };
                    let pool = f.pool.ok_or("no coarse-grained VRAM pool")?;
                    let mut g: usize = 0;
                    // POOL_INFO_RUNTIME_ALLOC_GRANULE = 6.
                    unsafe { (lib.pool_get_info)(pool, 6, &mut g as *mut _ as *mut c_void) };
                    Ok((lib, pool, g.max(4096) as u64))
                };
                let (lib, pool, g) = match setup() {
                    Ok(x) => x,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(g));
                for c in rx {
                    match c {
                        Cmd::Create(bytes, r) => {
                            let mut h = Handle64 { handle: 0 };
                            // MEMORY_TYPE_NONE = 0.
                            let st = unsafe { (lib.handle_create)(pool, bytes as usize, 0, 0, &mut h) };
                            let _ = r.send(if st == OK { Ok(h.handle) } else { Err(format!("hsa_amd_vmem_handle_create: {st}")) });
                        }
                        Cmd::Export(h, r) => {
                            let mut fd: i32 = -1;
                            let st = unsafe { (lib.export)(&mut fd, Handle64 { handle: h }, 0) };
                            let _ = r.send(if st == OK && fd >= 0 {
                                Ok(unsafe { OwnedFd::from_raw_fd(fd) })
                            } else {
                                Err(format!("hsa_amd_vmem_export_shareable_handle: {st}"))
                            });
                        }
                        Cmd::Release(h) => {
                            unsafe { (lib.release)(Handle64 { handle: h }) };
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let granule = ready_rx.recv().map_err(|_| "the HSA thread died".to_string())??;
        Ok(Hsa { tx, granule })
    }

    fn create(&self, bytes: u64) -> Result<u64, String> {
        let (t, r) = mpsc::channel();
        self.tx.send(Cmd::Create(bytes, t)).map_err(|_| "HSA thread gone")?;
        r.recv().map_err(|_| "HSA thread gone".to_string())?
    }
    fn export(&self, h: u64) -> Result<OwnedFd, String> {
        let (t, r) = mpsc::channel();
        self.tx.send(Cmd::Export(h, t)).map_err(|_| "HSA thread gone")?;
        r.recv().map_err(|_| "HSA thread gone".to_string())?
    }
    fn release(&self, h: u64) {
        let _ = self.tx.send(Cmd::Release(h));
    }
}

/// One layout's blocks: a worker's weights pool, one block a granule.
pub struct Blocks {
    pub granule: u64,
    pub handles: Vec<Option<u64>>,
    pub filled: bool,
    pub mappers: BTreeSet<String>,
    pub last: Instant,
}

/// The ledger: (worker, its options' fingerprint, the worker's key) -> blocks.
pub struct Ledger {
    pub hsa: Hsa,
    pub keys: BTreeMap<String, Blocks>,
}

impl Ledger {
    /// Blocks [first, first + count) of `key` for `worker` (made as needed), exported; and whether
    /// the whole key already holds its contents.
    pub fn give(&mut self, key: &str, worker: &str, first: usize, count: usize, granule: u64) -> Result<(Vec<OwnedFd>, bool), String> {
        // The worker's map granule (VMem's, 2 MiB here); blocks are made that size, a whole
        // number of the card's allocation granule.
        if granule == 0 || granule % self.hsa.granule != 0 {
            return Err(format!("granule {granule} is not a multiple of the card's {}", self.hsa.granule));
        }
        let b = self.keys.entry(key.to_string()).or_insert_with(|| Blocks { granule, handles: Vec::new(), filled: false, mappers: BTreeSet::new(), last: Instant::now() });
        if b.handles.len() < first + count {
            b.handles.resize(first + count, None);
        }
        let mut fds = Vec::with_capacity(count);
        for k in first..first + count {
            if b.handles[k].is_none() {
                b.handles[k] = Some(self.hsa.create(granule)?);
                b.filled = false;
            }
            fds.push(self.hsa.export(b.handles[k].unwrap())?);
        }
        b.mappers.insert(worker.to_string());
        b.last = Instant::now();
        Ok((fds, b.filled))
    }

    pub fn filled(&mut self, key: &str) {
        if let Some(b) = self.keys.get_mut(key) {
            b.filled = b.handles.iter().all(|h| h.is_some());
        }
    }

    /// Blocks a worker unmapped and flushed: released (the driver frees the pages once no one maps them).
    pub fn unmapped(&mut self, key: &str, list: &str) -> u64 {
        let Some(b) = self.keys.get_mut(key) else { return 0 };
        let mut n = 0;
        for part in list.split(',') {
            let (a, z) = match part.split_once('-') {
                Some((a, z)) => (a.parse::<usize>().unwrap_or(usize::MAX), z.parse::<usize>().unwrap_or(0)),
                None => {
                    let a = part.parse::<usize>().unwrap_or(usize::MAX);
                    (a, a)
                }
            };
            for k in a..=z.min(b.handles.len().saturating_sub(1)) {
                if let Some(h) = b.handles[k].take() {
                    self.hsa.release(h);
                    n += 1;
                }
            }
        }
        if n > 0 {
            b.filled = false;
        }
        n
    }

    /// A worker is gone: its mappings with it (the blocks stay, for its next start).
    pub fn exited(&mut self, worker: &str) {
        for b in self.keys.values_mut() {
            b.mappers.remove(worker);
        }
    }

    /// Releases the least recently used keys no worker maps until `need` bytes are released.
    pub fn release_idle(&mut self, need: u64) -> u64 {
        let mut idle: Vec<(Instant, String)> = self.keys.iter().filter(|(_, b)| b.mappers.is_empty()).map(|(k, b)| (b.last, k.clone())).collect();
        idle.sort();
        let mut freed = 0;
        for (_, k) in idle {
            if freed >= need {
                break;
            }
            if let Some(b) = self.keys.remove(&k) {
                for h in b.handles.into_iter().flatten() {
                    self.hsa.release(h);
                    freed += b.granule;
                }
            }
        }
        freed
    }

    pub fn bytes(&self) -> (u64, u64) {
        let held: u64 = self.keys.values().map(|b| b.handles.iter().flatten().count() as u64 * b.granule).sum();
        let idle: u64 = self.keys.values().filter(|b| b.mappers.is_empty()).map(|b| b.handles.iter().flatten().count() as u64 * b.granule).sum();
        (held, idle)
    }
}
