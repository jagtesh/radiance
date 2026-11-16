//! Phase 3e: VRAM blocks the manager owns (docs/MANAGER.md §12). With `vram-blocks = on`, a worker
//! started with --mem-vram-blocks backs its weights pool with blocks made here
//! (`hsa_amd_vmem_handle_create`), handed over as dma-buf descriptors
//! (`hsa_amd_vmem_export_shareable_handle`, a fresh descriptor each hand-off, closed after) and
//! imported by the worker. A block outlives the worker, so a restart of the same layout finds its
//! weights on the card. The manager creates no queue and runs no kernel: its HSA context costs no
//! VRAM. HSA is loaded with dlopen only when the option is on, and every call runs on one thread.
//!
//! The rules the probe set (VMEM_SHARING_PROBE.md): a worker unmaps and flushes in its own process
//! before it reports granules dropped (UNMAPPED); only then are they released here; release is
//! refcounted by the driver, so a block still mapped elsewhere keeps its pages.
//!
//! The worker cuts its pool into blocks, one a park group, and maps each block whole. Two facts
//! of the runtime set that shape: ROCr keeps a dup of the descriptor for every imported handle
//! while it is mapped (one handle a 2 MiB granule ran a worker into its open-file limit at 2 GiB),
//! and `hsa_amd_vmem_map` ignores its offset (a block cannot be mapped in pieces).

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
    /// For the ledger's tests and the manager's e2e tests (RADIANCE_MANAGER_FAKE_HSA): handles
    /// 1, 2, ... and /dev/null for an export; `released` gets every released handle.
    pub fn fake(granule: u64, released: std::sync::Arc<std::sync::Mutex<Vec<u64>>>) -> Hsa {
        Self::fake_on(granule, released, None)
    }

    /// The same on a fake card (a directory with mem_info_vram_used, as the arbiter reads it): a
    /// created block is on the card until it is released, as a real one is.
    pub fn fake_on(granule: u64, released: std::sync::Arc<std::sync::Mutex<Vec<u64>>>, card: Option<std::path::PathBuf>) -> Hsa {
        let (tx, rx) = mpsc::channel::<Cmd>();
        std::thread::spawn(move || {
            let mut next = 0u64;
            let mut sizes: std::collections::HashMap<u64, u64> = Default::default();
            let used = |delta: i64| {
                if let Some(d) = &card {
                    let p = d.join("mem_info_vram_used");
                    let v: i64 = std::fs::read_to_string(&p).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0);
                    let _ = std::fs::write(&p, (v + delta).max(0).to_string());
                }
            };
            for c in rx {
                match c {
                    Cmd::Create(bytes, r) => {
                        next += 1;
                        sizes.insert(next, bytes);
                        used(bytes as i64);
                        let _ = r.send(Ok(next));
                    }
                    Cmd::Export(_, r) => {
                        let _ = r.send(std::fs::File::open("/dev/null").map(OwnedFd::from).map_err(|e| e.to_string()));
                    }
                    Cmd::Release(h) => {
                        used(-(sizes.remove(&h).unwrap_or(0) as i64));
                        released.lock().unwrap().push(h)
                    }
                }
            }
        });
        Hsa { tx, granule }
    }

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

/// One layout's blocks: a worker's weights pool as the worker cut it (one block a park group).
pub struct Blocks {
    pub granule: u64,
    /// Each block's bytes; a handle for each that exists.
    pub sizes: Vec<u64>,
    pub handles: Vec<Option<u64>>,
    pub filled: bool,
    pub mappers: BTreeSet<String>,
    pub last: Instant,
}

impl Blocks {
    fn held(&self) -> u64 {
        (0..self.handles.len()).filter(|&k| self.handles[k].is_some()).map(|k| self.sizes[k]).sum()
    }
}

/// The ledger: "<worker>|<its options' and binary's fingerprint>|<the worker's layout key>" -> blocks.
pub struct Ledger {
    pub hsa: Hsa,
    pub keys: BTreeMap<String, Blocks>,
}

impl Ledger {
    /// Blocks `first`.. of `key`, of `sizes` granules each, for `worker`: made as needed and
    /// exported. The answer says whether the whole key already holds its contents. With
    /// `first` 0 the worker's other keys, which it can no longer map, are released.
    pub fn give(&mut self, key: &str, worker: &str, first: usize, sizes: &[u64], granule: u64) -> Result<(Vec<OwnedFd>, bool), String> {
        // The worker's map granule (VMem's, 2 MiB here) is a whole number of the card's (4 KiB).
        if granule == 0 || granule % self.hsa.granule != 0 {
            return Err(format!("granule {granule} is not a multiple of the card's {}", self.hsa.granule));
        }
        if sizes.is_empty() || sizes.contains(&0) {
            return Err("a block of no granules".into());
        }
        if first + sizes.len() > crate::protocol::MAX_VRAM_BLOCKS {
            return Err(format!("more than {} blocks a key", crate::protocol::MAX_VRAM_BLOCKS));
        }
        if first == 0 {
            // One weights pool a worker: whatever else is kept under its name is of another
            // layout, options or build, and nothing will map it again.
            self.release_of(worker, key);
        }
        let bytes: Vec<u64> = sizes.iter().map(|n| n * granule).collect();
        if let Some(b) = self.keys.get(key) {
            // The same key must be the same cut (the worker's key names it).
            let same = b.granule == granule && first <= b.sizes.len()
                && b.sizes[first..].iter().zip(&bytes).all(|(a, z)| a == z);
            if !same {
                return Err("the key's layout differs from what it was made with".into());
            }
        } else if first != 0 {
            return Err(format!("block {first} of a key that has no block 0"));
        }
        let b = self.keys.entry(key.to_string()).or_insert_with(|| Blocks {
            granule, sizes: Vec::new(), handles: Vec::new(), filled: false, mappers: BTreeSet::new(), last: Instant::now(),
        });
        for (i, z) in bytes.iter().enumerate() {
            if first + i == b.sizes.len() {
                b.sizes.push(*z);
                b.handles.push(None);
                b.filled = false;
            }
        }
        let mut fds = Vec::with_capacity(bytes.len());
        for k in first..first + bytes.len() {
            if b.handles[k].is_none() {
                b.handles[k] = Some(self.hsa.create(b.sizes[k])?);
                b.filled = false;
            }
            fds.push(self.hsa.export(b.handles[k].unwrap())?);
        }
        b.mappers.insert(worker.to_string());
        b.last = Instant::now();
        Ok((fds, b.filled))
    }

    fn drop_key(&mut self, key: &str) -> u64 {
        let Some(b) = self.keys.remove(key) else { return 0 };
        let bytes = b.held();
        for h in b.handles.into_iter().flatten() {
            self.hsa.release(h);
        }
        bytes
    }

    /// Every key under `worker`'s name but `keep` that no other worker maps: released. Bytes.
    pub fn release_of(&mut self, worker: &str, keep: &str) -> u64 {
        let prefix = format!("{worker}|");
        let stale: Vec<String> = self.keys.iter()
            .filter(|(k, b)| k.as_str() != keep && k.starts_with(&prefix) && b.mappers.iter().all(|m| m == worker))
            .map(|(k, _)| k.clone()).collect();
        stale.iter().map(|k| self.drop_key(k)).sum()
    }

    /// A startup claim of `worker` was granted net of its idle keys under `prefix`: they are its
    /// own from now (no other claim releases them) until it maps them, asks for another key, or exits.
    pub fn reserve(&mut self, prefix: &str, worker: &str) {
        for (_, b) in self.keys.iter_mut().filter(|(k, b)| k.starts_with(prefix) && b.mappers.is_empty()) {
            b.mappers.insert(worker.to_string());
        }
    }

    pub fn filled(&mut self, key: &str) {
        if let Some(b) = self.keys.get_mut(key) {
            b.filled = b.handles.iter().all(|h| h.is_some());
        }
    }

    /// Blocks ("a-b,c,...", indices) a worker unmapped and flushed: released (the driver frees
    /// the pages: no one maps them). The key is no longer whole. Bytes released.
    pub fn unmapped(&mut self, key: &str, list: &str) -> u64 {
        let Some(b) = self.keys.get_mut(key) else { return 0 };
        let mut freed = 0;
        for part in list.split(',') {
            let (a, z) = match part.split_once('-') {
                Some((a, z)) => (a.parse::<usize>(), z.parse::<usize>()),
                None => (part.parse::<usize>(), part.parse::<usize>()),
            };
            let (Ok(a), Ok(z)) = (a, z) else { continue };
            for k in a..=z.min(b.handles.len().saturating_sub(1)) {
                if k >= b.handles.len() {
                    break;
                }
                if let Some(h) = b.handles[k].take() {
                    self.hsa.release(h);
                    freed += b.sizes[k];
                    b.filled = false;
                }
            }
        }
        freed
    }

    /// A worker is gone: its mappings with it (the blocks stay for its next start).
    pub fn exited(&mut self, worker: &str) {
        for b in self.keys.values_mut() {
            b.mappers.remove(worker);
        }
    }

    /// Bytes of the idle keys under `prefix` ("<worker>|<fingerprint>|"): what a start of that
    /// worker with those options maps again instead of committing.
    pub fn idle_under(&self, prefix: &str) -> u64 {
        self.keys.iter().filter(|(k, b)| k.starts_with(prefix) && b.mappers.is_empty()).map(|(_, b)| b.held()).sum()
    }

    /// Releases the least recently used keys no worker maps until `need` bytes are released;
    /// keys under `keep` (the claimer's own, which its start maps again) stay.
    pub fn release_idle(&mut self, need: u64, keep: &str) -> u64 {
        let mut idle: Vec<(Instant, String)> = self.keys.iter()
            .filter(|(k, b)| b.mappers.is_empty() && (keep.is_empty() || !k.starts_with(keep)))
            .map(|(k, b)| (b.last, k.clone())).collect();
        idle.sort();
        let mut freed = 0;
        for (_, k) in idle {
            if freed >= need {
                break;
            }
            freed += self.drop_key(&k);
        }
        freed
    }

    /// The idle keys of `worker` that are not under `keep`: nothing maps them again.
    pub fn release_stale(&mut self, worker: &str, keep: &str) -> u64 {
        let prefix = format!("{worker}|");
        let stale: Vec<String> = self.keys.iter()
            .filter(|(k, b)| k.starts_with(&prefix) && !k.starts_with(keep) && b.mappers.is_empty())
            .map(|(k, _)| k.clone()).collect();
        stale.iter().map(|k| self.drop_key(k)).sum()
    }

    pub fn bytes(&self) -> (u64, u64) {
        let held: u64 = self.keys.values().map(|b| b.held()).sum();
        let idle: u64 = self.keys.values().filter(|b| b.mappers.is_empty()).map(|b| b.held()).sum();
        (held, idle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const G: u64 = 2 << 20;
    const MIB: u64 = 1 << 20;

    fn ledger() -> (Ledger, Arc<Mutex<Vec<u64>>>) {
        let rel = Arc::new(Mutex::new(Vec::new()));
        (Ledger { hsa: Hsa::fake(4096, rel.clone()), keys: Default::default() }, rel)
    }
    fn released(rel: &Arc<Mutex<Vec<u64>>>, l: &Ledger) -> Vec<u64> {
        // The fake's thread takes commands in order: a create answered after the releases.
        let _ = l.hsa.create(1);
        let mut v = rel.lock().unwrap().clone();
        v.sort();
        v
    }
    // 150 MiB as 64, 64 and 22 MiB: sizes in granules.
    const CUT: [u64; 3] = [32, 32, 11];

    #[test]
    fn a_restart_gets_the_same_blocks_filled() {
        let (mut l, rel) = ledger();
        let (fds, filled) = l.give("w|f|k", "w", 0, &CUT, G).unwrap();
        assert_eq!((fds.len(), filled), (3, false));
        assert_eq!(l.keys["w|f|k"].sizes, vec![64 * MIB, 64 * MIB, 22 * MIB]);
        assert_eq!(l.bytes(), (150 * MIB, 0));
        l.filled("w|f|k");
        l.exited("w");
        assert_eq!(l.bytes(), (150 * MIB, 150 * MIB));
        assert_eq!(l.idle_under("w|f|"), 150 * MIB);
        assert_eq!(l.idle_under("w|other|"), 0);
        let (_, filled) = l.give("w|f|k", "w", 0, &CUT, G).unwrap();
        assert!(filled);
        assert_eq!(l.keys["w|f|k"].handles, vec![Some(1), Some(2), Some(3)]);
        assert!(released(&rel, &l).is_empty());
    }

    #[test]
    fn batches_and_bad_asks() {
        let (mut l, _) = ledger();
        assert_eq!(l.give("w|f|k", "w", 0, &CUT[..2], G).unwrap().0.len(), 2);
        // Not filled before the last batch exists, whatever the worker says.
        l.filled("w|f|k");
        let (fds, filled) = l.give("w|f|k", "w", 2, &CUT[2..], G).unwrap();
        assert_eq!((fds.len(), filled), (1, false));
        assert!(l.give("w|f|k", "w", 4, &[1], G).is_err());            // a hole
        assert!(l.give("w|f|k", "w", 1, &[33], G).is_err());           // another cut for the same key
        assert!(l.give("w|f|q", "w", 1, &[1], G).is_err());            // no block 0
        assert!(l.give("w|f|q", "w", 0, &[1], 3000).is_err());
        assert!(l.give("w|f|q", "w", 0, &[], G).is_err());
        assert!(l.give("w|f|q", "w", 0, &[1, 0], G).is_err());
        assert!(l.give("w|f|q", "w", 0, &vec![1; crate::protocol::MAX_VRAM_BLOCKS + 1], G).is_err());
    }

    #[test]
    fn unmapped_blocks_are_released_and_the_key_is_no_longer_whole() {
        let (mut l, rel) = ledger();
        l.give("w|f|k", "w", 0, &CUT, G).unwrap();
        l.filled("w|f|k");
        assert_eq!(l.unmapped("w|f|k", "1-2"), 86 * MIB);
        assert_eq!(released(&rel, &l), vec![2, 3]);
        assert!(!l.keys["w|f|k"].filled);
        assert_eq!(l.bytes().0, 64 * MIB);
        // Twice, out of range, not numbers, an unknown key: nothing more.
        assert_eq!(l.unmapped("w|f|k", "1,2,x,7-900"), 0);
        assert_eq!(l.unmapped("w|f|nokey", "0-5"), 0);
        // The worker's next start: the missing blocks are made again, so not filled.
        l.exited("w");
        let (fds, filled) = l.give("w|f|k", "w", 0, &CUT, G).unwrap();
        assert!(!filled && fds.len() == 3);
        l.filled("w|f|k");
        assert!(l.keys["w|f|k"].filled);
    }

    #[test]
    fn idle_release_spares_the_claimers_own_and_takes_the_oldest() {
        let (mut l, rel) = ledger();
        l.give("a|f|k", "a", 0, &[32], G).unwrap();
        l.give("b|f|k", "b", 0, &[32], G).unwrap();
        l.give("c|f|k", "c", 0, &[32], G).unwrap();
        l.exited("a");
        l.exited("b");
        // A granted start of b holds its key against other claims until it exits.
        l.reserve("b|f|", "b");
        assert_eq!(l.release_idle(1 << 40, ""), 64 * MIB);
        assert_eq!(released(&rel, &l), vec![1]);
        l.exited("b");
        l.give("a|f|k", "a", 0, &[32], G).unwrap();
        l.exited("a");
        // c maps its key: never released. a's are the claimer's own.
        assert_eq!(l.release_idle(1 << 40, "a|f|"), 64 * MIB);
        assert_eq!(released(&rel, &l), vec![1, 2]);
        assert_eq!(l.release_idle(1, ""), 64 * MIB);
        assert_eq!(l.bytes(), (64 * MIB, 0));
    }

    #[test]
    fn another_layout_or_build_of_the_same_worker_replaces_its_old_keys() {
        let (mut l, rel) = ledger();
        l.give("w|f1|k", "w", 0, &[32], G).unwrap();
        l.give("x|f1|k", "x", 0, &[32], G).unwrap();
        l.exited("w");
        l.exited("x");
        assert_eq!(l.release_stale("w", "w|f1|"), 0);
        assert_eq!(l.release_stale("w", "w|f2|"), 64 * MIB);
        l.give("w|f2|k", "w", 0, &[32], G).unwrap();
        l.exited("w");
        // The same options, another layout key: the old one goes when the new one is asked for.
        l.give("w|f2|k2", "w", 0, &[16, 16], G).unwrap();
        assert_eq!(l.keys.keys().cloned().collect::<Vec<_>>(), vec!["w|f2|k2".to_string(), "x|f1|k".to_string()]);
        assert_eq!(released(&rel, &l), vec![1, 3]);
        // The manager's blocks turned off: release_of with nothing to keep.
        l.exited("w");
        assert_eq!(l.release_of("w", ""), 64 * MIB);
    }
}
