//! The manager's host-RAM allocator (docs/MANAGER.md §7.1): a pool of pre-faulted memory files
//! ("chunks") of one size. A save asks for room and gets a list of chunks, which the next start of
//! that model adopts; the list goes back to the pool when a newer save replaces it.
//!
//! The pool is general on purpose: phase 3 moves the engines' host store (parked KV, snapshots)
//! onto the same chunks (docs/MANAGER.md §12). Owners are names, not models.
//!
//! Why pre-fault: writing into fresh shmem pages runs at ~3.6 GiB/s on this host (the kernel
//! allocating and zeroing them, single-threaded in effect), into pages that already exist at
//! ~6.8 GiB/s. A chunk is faulted through a MADV_HUGEPAGE mapping (MADV_POPULATE_WRITE: pages
//! allocated and zeroed in the page cache, in 2 MiB folios where compaction can make them;
//! fallocate if that fails); the cost moves to the background, off a worker's exit.
//!
//! Life of a chunk: Free (faulted or not) -> Held by an owner -> released: Free, not faulted (its
//! holder may have punched holes) -> faulted again in the background. Maintenance (every
//! `check-ms`, and when woken):
//!   - fault the free chunks that are not;
//!   - grow by `grow-step` when faulted free space is under `grow-watermark`, never past `max`
//!     nor past MemAvailable - mem-host-reserve-mib - `shrink-below` (host RAM is tight);
//!   - shrink when MemAvailable - mem-host-reserve-mib is under `shrink-below`: free chunks above
//!     the initial size are dropped, the longest unused first; when MemAvailable is under
//!     mem-host-reserve-mib itself, free chunks below the initial size go too (logged).

use std::collections::{BTreeMap, VecDeque};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PoolOpts {
    pub chunk_bytes: u64,
    pub initial_bytes: u64,
    pub grow_watermark_bytes: u64,
    pub grow_step_bytes: u64,
    pub max_bytes: u64,
    /// MemAvailable - reserve under this: shrink; growth keeps this much room too.
    pub shrink_below_bytes: u64,
    /// mem-host-reserve-mib: host RAM never filled.
    pub reserve_bytes: u64,
    pub check: Duration,
    /// Hysteresis (audit 2026-11-16 §3.4: the pool grew until room was gone, the next small host
    /// claim took a worker's whole layer set back, and the pool grew again). Growth needs this
    /// much room left over after the chunk, beyond shrink-below; and after pressure took anything
    /// back the pool does not grow for `regrow_hold`.
    pub grow_room_bytes: u64,
    pub regrow_hold: Duration,
}

struct Chunk {
    id: u64,
    fd: OwnedFd,
    faulted: bool,
    since: Instant,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct PoolStats {
    pub chunk_bytes: u64,
    pub chunks: usize,
    pub bytes: u64,
    pub free_faulted: usize,
    pub free_unfaulted: usize,
    pub held: usize,
    pub held_by: BTreeMap<String, usize>,
    pub grown_chunks: u64,
    pub shrunk_chunks: u64,
    pub faulted_bytes: u64,
    pub fault_seconds: f64,
    /// Asks refused for lack of room (the save went to the directories).
    pub refused: u64,
}

struct Inner {
    free: VecDeque<Chunk>,
    held: BTreeMap<u64, (String, Chunk)>,
    next_id: u64,
    stats: PoolStats,
    stop: bool,
}

/// What the pool may take back, in order, when host RAM runs short (docs/MANAGER.md §7.2): layer
/// copies first (clean: the engines re-read the file), saved KV of stopped models last.
pub trait Reclaim: Send + Sync {
    /// Asks the workers holding layer copies (but `skip`) to give them back; returns the bytes now free.
    fn reclaim_layers(&self, need: u64, skip: &str) -> u64;
    /// Drops saved KV of stopped models, oldest first; returns the bytes freed.
    fn drop_saved(&self, need: u64) -> u64;
    /// Last rung (H4): stops the least recently used idle worker, cleanly (it saves its KV), so
    /// the kernel does not kill one; returns its name, or None with no idle worker.
    fn stop_idle(&self) -> Option<String> { None }
}

pub struct HostPool {
    pub opts: PoolOpts,
    reclaim: Mutex<Option<std::sync::Weak<dyn Reclaim>>>,
    /// Growth asked for by a short partial take (layer copies), done at the next tick.
    wanted: std::sync::atomic::AtomicU64,
    /// When host pressure last took something back (free chunks, layer copies, saved KV).
    pressure_at: Mutex<Option<Instant>>,
    inner: Mutex<Inner>,
    wake: Condvar,
    /// MemAvailable in bytes (tests inject their own).
    avail: Box<dyn Fn() -> i64 + Send + Sync>,
    log: Box<dyn Fn(&str) + Send + Sync>,
}

/// MemAvailable from /proc/meminfo, bytes; -1 when unreadable. Tests set
/// RADIANCE_MANAGER_MEMAVAILABLE_FILE to a file holding the bytes to read instead.
pub fn mem_available() -> i64 {
    if let Ok(f) = std::env::var("RADIANCE_MANAGER_MEMAVAILABLE_FILE") {
        return std::fs::read_to_string(f).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(-1);
    }
    let Ok(t) = std::fs::read_to_string("/proc/meminfo") else { return -1 };
    for l in t.lines() {
        if let Some(v) = l.strip_prefix("MemAvailable:") {
            return v.trim().trim_end_matches(" kB").trim().parse::<i64>().map(|k| k * 1024).unwrap_or(-1);
        }
    }
    -1
}

fn new_chunk_fd(id: u64, bytes: u64) -> std::io::Result<OwnedFd> {
    let name = std::ffi::CString::new(format!("radiance-pool-{id}")).unwrap();
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // Full size from the start: a chunk handed out unfaulted (take_growing) is written in place,
    // and within_size gives huge pages only inside i_size.
    if unsafe { libc::ftruncate(fd.as_raw_fd(), bytes as i64) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(fd)
}

/// Allocates (and zeroes) every page of the chunk, in 2 MiB pages where the kernel can make them.
/// fallocate alone tries huge folios but never compacts for them (defrag=madvise, the default), so
/// on a fragmented host nearly all fell back to 4 KiB pages (2026-11-16: 128 of 128 for a 256 MiB
/// chunk, the 20 GiB pool with none). A MADV_HUGEPAGE mapping compacts for its folios;
/// MADV_POPULATE_WRITE faults every page (only the holes, in a chunk given back). The hint lives in
/// the mapping, the folios stay in the file after the unmap. Falls back to fallocate.
fn fault(fd: RawFd, bytes: u64) -> bool {
    const MADV_POPULATE_WRITE: libc::c_int = 23;
    unsafe {
        if libc::ftruncate(fd, bytes as i64) != 0 {
            return false;
        }
        let p = libc::mmap(std::ptr::null_mut(), bytes as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
        if p != libc::MAP_FAILED {
            libc::madvise(p, bytes as usize, libc::MADV_HUGEPAGE);
            let ok = libc::madvise(p, bytes as usize, MADV_POPULATE_WRITE) == 0;
            libc::munmap(p, bytes as usize);
            if ok {
                return true;
            }
        }
        libc::fallocate(fd, 0, 0, bytes as i64) == 0
    }
}

impl HostPool {
    pub fn new(
        opts: PoolOpts,
        avail: Box<dyn Fn() -> i64 + Send + Sync>,
        log: Box<dyn Fn(&str) + Send + Sync>,
    ) -> Arc<HostPool> {
        let stats = PoolStats { chunk_bytes: opts.chunk_bytes, ..Default::default() };
        Arc::new(HostPool {
            opts,
            inner: Mutex::new(Inner { free: VecDeque::new(), held: BTreeMap::new(), next_id: 1, stats, stop: false }),
            reclaim: Mutex::new(None),
            wanted: std::sync::atomic::AtomicU64::new(0),
            pressure_at: Mutex::new(None),
            wake: Condvar::new(),
            avail,
            log,
        })
    }

    pub fn set_reclaim(&self, r: std::sync::Weak<dyn Reclaim>) {
        *self.reclaim.lock().unwrap() = Some(r);
    }

    fn reclaimer(&self) -> Option<Arc<dyn Reclaim>> {
        self.reclaim.lock().unwrap().as_ref().and_then(|w| w.upgrade())
    }

    /// Bytes the host can still give the pool: MemAvailable - reserve - shrink-below.
    fn room(&self) -> i64 {
        let a = (self.avail)();
        if a < 0 {
            return 0;
        }
        a - self.opts.reserve_bytes as i64 - self.opts.shrink_below_bytes as i64
    }

    fn note_pressure(&self) {
        *self.pressure_at.lock().unwrap() = Some(Instant::now());
    }

    /// Growth is held back for a while after pressure took something back.
    fn held_back(&self) -> bool {
        self.pressure_at.lock().unwrap().is_some_and(|t| t.elapsed() < self.opts.regrow_hold)
    }

    fn total(i: &Inner) -> usize {
        i.free.len() + i.held.len()
    }

    /// The background thread: the initial fill, then maintenance until `stop`.
    pub fn start(self: &Arc<Self>) {
        let me = self.clone();
        std::thread::Builder::new()
            .name("host-pool".into())
            .spawn(move || {
                loop {
                    me.tick();
                    let i = me.inner.lock().unwrap();
                    if i.stop {
                        return;
                    }
                    let (i, _) = me.wake.wait_timeout(i, me.opts.check).unwrap();
                    if i.stop {
                        return;
                    }
                }
            })
            .unwrap();
    }

    pub fn stop(&self) {
        self.inner.lock().unwrap().stop = true;
        self.wake.notify_all();
    }

    /// One round of maintenance (public for tests): fault, grow, shrink.
    pub fn tick(&self) {
        let cb = self.opts.chunk_bytes;
        // Fault what is free and not faulted, one chunk at a time without the lock held.
        loop {
            let c = {
                let mut i = self.inner.lock().unwrap();
                match i.free.iter().position(|c| !c.faulted) {
                    Some(k) => i.free.remove(k).unwrap(),
                    None => break,
                }
            };
            let t0 = Instant::now();
            let ok = fault(c.fd.as_raw_fd(), cb);
            let mut i = self.inner.lock().unwrap();
            i.stats.fault_seconds += t0.elapsed().as_secs_f64();
            if ok {
                i.stats.faulted_bytes += cb;
            }
            i.free.push_back(Chunk { faulted: ok, ..c });
            if !ok {
                break;
            }
        }
        // Grow: up to the initial size first, then by steps under the watermark.
        let (total, faulted_free) = {
            let i = self.inner.lock().unwrap();
            (Self::total(&i) as u64 * cb, i.free.iter().filter(|c| c.faulted).count() as u64 * cb)
        };
        let asked = self.wanted.swap(0, std::sync::atomic::Ordering::SeqCst);
        let want = if total < self.opts.initial_bytes {
            self.opts.initial_bytes - total
        } else if faulted_free < self.opts.grow_watermark_bytes {
            self.opts.grow_step_bytes
        } else {
            0
        };
        let want = want.max(asked.div_ceil(cb) * cb);
        let want = want.min(self.opts.max_bytes.saturating_sub(total));
        let mut grown = 0u64;
        let t0 = Instant::now();
        while grown < want {
            if self.held_back() {
                break;
            }
            if self.room() < (cb + self.opts.grow_room_bytes) as i64 {
                if grown == 0 && want > 0 {
                    self.note_once("host RAM too short to grow (MemAvailable - mem-host-reserve-mib - hot-cache-pool-shrink-below-mib - hot-cache-pool-grow-room-mib)");
                }
                break;
            }
            let id = {
                let mut i = self.inner.lock().unwrap();
                i.next_id += 1;
                i.next_id - 1
            };
            let Ok(fd) = new_chunk_fd(id, cb) else { break };
            let ok = fault(fd.as_raw_fd(), cb);
            let mut i = self.inner.lock().unwrap();
            if ok {
                i.stats.faulted_bytes += cb;
            }
            i.free.push_back(Chunk { id, fd, faulted: ok, since: Instant::now() });
            i.stats.grown_chunks += 1;
            grown += cb;
            if !ok {
                break;
            }
        }
        if grown > 0 {
            let s = t0.elapsed().as_secs_f64();
            let mut i = self.inner.lock().unwrap();
            i.stats.fault_seconds += s;
            let total = Self::total(&i) as u64 * cb;
            drop(i);
            (self.log)(&format!(
                "pool: grew by {:.2} GiB to {:.2} GiB, pre-faulted in {:.2} s ({:.1} GiB/s)",
                gib(grown),
                gib(total),
                s,
                gib(grown) / s.max(1e-9)
            ));
        }
        // Shrink under host pressure (docs/MANAGER.md §7.2), MemAvailable read anew each time (the
        // hypervisor may take this guest's RAM back at any moment). What costs least goes first:
        // free chunks (room kept ahead, never worth an engine or a worker's RAM copies), below the
        // initial size too; then layer copies, only what is still short (the reclaimer takes the
        // set that fits best); then, when MemAvailable is under mem-host-reserve-mib itself, the
        // saved KV of stopped models, oldest first.
        if self.room() < 0 {
            let avail = (self.avail)();
            let room0 = self.room();
            let severe = avail >= 0 && (avail as u64) < self.opts.reserve_bytes;
            let mut dropped = 0u64;
            let mut i = self.inner.lock().unwrap();
            let before = Self::total(&i) as u64 * cb;
            while (room0 + (dropped * cb) as i64) < 0 {
                let Some(k) = i.free.iter().enumerate().min_by_key(|(_, c)| c.since).map(|(k, _)| k) else { break };
                i.free.remove(k);
                i.stats.shrunk_chunks += 1;
                dropped += 1;
            }
            let total = Self::total(&i) as u64 * cb;
            drop(i);
            if dropped > 0 {
                self.note_pressure();
                let below = before.min(self.opts.initial_bytes).saturating_sub(total);
                (self.log)(&format!(
                    "pool: host RAM short (MemAvailable {:.2} GiB), released {} free chunks ({:.2} GiB), now {:.2} GiB{}",
                    gib(avail.max(0) as u64),
                    dropped,
                    gib(dropped * cb),
                    gib(total),
                    if below > 0 {
                        format!("; {:.2} GiB of it below the initial size", gib(below))
                    } else {
                        String::new()
                    }
                ));
            }
            // Still short with the free chunks gone: layer copies, as much as is still needed.
            let short = -(room0 + (dropped * cb) as i64);
            if short > 0 {
                if let Some(r) = self.reclaimer() {
                    let freed = r.reclaim_layers(short as u64, "");
                    if freed > 0 {
                        self.note_pressure();
                        (self.log)(&format!(
                            "pool: host RAM short by {:.2} GiB with no free chunk left: {:.2} GiB of layer copies taken back (rung H0)",
                            gib(short as u64),
                            gib(freed)
                        ));
                    }
                }
            }
            if severe && self.room() < 0 {
                if let Some(r) = self.reclaimer() {
                    let freed = r.drop_saved((-self.room()) as u64);
                    if freed > 0 {
                        self.note_pressure();
                        (self.log)(&format!("pool: host RAM short: {:.2} GiB of saved KV of stopped models dropped", gib(freed)));
                    }
                }
            }
            // Still under the reserve with nothing of the pool's left to give: an idle engine
            // goes, one a tick, before the kernel's OOM killer takes one mid-request.
            let avail = (self.avail)();
            if avail >= 0 && (avail as u64) < self.opts.reserve_bytes {
                let free_left = self.inner.lock().unwrap().free.len();
                if free_left == 0 {
                    if let Some(name) = self.reclaimer().and_then(|r| r.stop_idle()) {
                        (self.log)(&format!(
                            "pool: host RAM short (MemAvailable {:.2} GiB under mem-host-reserve-mib) with the pool's free chunks gone: stopping {name}, the least recently used idle worker (rung H4)",
                            gib(avail as u64)));
                    }
                }
            }
        }
    }

    fn note_once(&self, what: &str) {
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut l = LAST.lock().unwrap();
        if l.is_none_or(|t| t.elapsed() > Duration::from_secs(300)) {
            *l = Some(Instant::now());
            (self.log)(&format!("pool: {what}"));
        }
    }

    /// Room for `bytes` for `owner`: chunks, faulted ones first, each a duplicate descriptor the
    /// caller hands on and closes. All or nothing; None when the pool cannot hold it now (the
    /// caller saves elsewhere). Wakes the maintenance thread to grow ahead.
    pub fn take(&self, owner: &str, bytes: u64) -> Option<Vec<(u64, OwnedFd)>> {
        let cb = self.opts.chunk_bytes;
        let n = bytes.div_ceil(cb).max(1) as usize;
        let mut i = self.inner.lock().unwrap();
        if n > crate::protocol::MAX_CHUNKS || i.free.len() < n {
            i.stats.refused += 1;
            drop(i);
            self.wake.notify_all();
            return None;
        }
        // Faulted first; among them the most recently used last (they are the warmest pages).
        let mut order: Vec<usize> = (0..i.free.len()).collect();
        order.sort_by_key(|&k| (!i.free[k].faulted, i.free[k].since));
        let picked: Vec<usize> = order.into_iter().take(n).collect();
        let mut out = Vec::with_capacity(n);
        let mut taken: Vec<Chunk> = Vec::with_capacity(n);
        let mut keep = VecDeque::with_capacity(i.free.len());
        for (k, c) in std::mem::take(&mut i.free).into_iter().enumerate() {
            if picked.contains(&k) { taken.push(c) } else { keep.push_back(c) }
        }
        i.free = keep;
        for c in taken {
            let Ok(d) = c.fd.try_clone() else { continue };
            out.push((c.id, d));
            i.held.insert(c.id, (owner.to_string(), c));
        }
        drop(i);
        self.wake.notify_all();
        Some(out)
    }

    /// `take` for a save at a worker's exit (docs/MANAGER.md §7.1): when the free chunks are short,
    /// the pool grows by what is missing now, within `max` and the host's room (MemAvailable -
    /// mem-host-reserve-mib - shrink-below; not the background growth's extra margin or its hold
    /// after pressure: the exiting worker's own chunks and RAM come back right after). The new
    /// chunks are not pre-faulted: the worker waits at most a second for the answer, and writing
    /// fresh pages costs about what faulting them first would. Live 2026-11-16 13:12: a 3.86 GiB
    /// save was sent to /dev/shm with 2 of 20 GiB free and the pool allowed to reach 48.
    pub fn take_growing(&self, owner: &str, bytes: u64) -> Option<Vec<(u64, OwnedFd)>> {
        let cb = self.opts.chunk_bytes;
        let n = bytes.div_ceil(cb).max(1) as usize;
        let (short, total) = {
            let i = self.inner.lock().unwrap();
            (n.saturating_sub(i.free.len()), Self::total(&i))
        };
        let max_chunks = (self.opts.max_bytes / cb) as usize;
        if short > 0 && n <= crate::protocol::MAX_CHUNKS && total + short <= max_chunks
            && self.room() >= (short as u64 * cb) as i64
        {
            let mut made = 0usize;
            for _ in 0..short {
                let id = {
                    let mut i = self.inner.lock().unwrap();
                    i.next_id += 1;
                    i.next_id - 1
                };
                let Ok(fd) = new_chunk_fd(id, cb) else { break };
                let mut i = self.inner.lock().unwrap();
                i.free.push_back(Chunk { id, fd, faulted: false, since: Instant::now() });
                i.stats.grown_chunks += 1;
                made += 1;
            }
            let total = Self::total(&self.inner.lock().unwrap()) as u64 * cb;
            (self.log)(&format!(
                "pool: grew by {:.2} GiB to {:.2} GiB for a save by {owner} of {:.2} GiB ({} free chunks were short; not pre-faulted, the save writes them)",
                gib(made as u64 * cb), gib(total), gib(bytes), short
            ));
        }
        self.take(owner, bytes)
    }

    /// Room for an engine's host allocation of `bytes` (a host claim, docs/MANAGER.md §7.2), made
    /// now, before the engine allocates. Only what is short, and what costs least first: free
    /// chunks (below the initial size too: an engine needs the RAM now), then layer copies of
    /// other workers (the reclaimer takes the set that fits the shortfall best, not every one),
    /// then saved KV of stopped models. Returns the bytes given back.
    ///
    /// It used to take layer copies first and whole: a 0.06 GiB claim cost Swift its 16 GiB of
    /// RAM copies while free chunks stood by, and its next restore read the file (2277 ms
    /// against 611; audit 2026-11-16 §3.4).
    pub fn make_room(&self, bytes: u64, skip: &str) -> u64 {
        let cb = self.opts.chunk_bytes;
        let short0 = bytes as i64 - self.room();
        if short0 <= 0 {
            return 0;
        }
        let mut freed = 0u64;
        let (mut from_free, mut from_layers, mut from_saved) = (0u64, 0u64, 0u64);
        {
            let mut i = self.inner.lock().unwrap();
            while short0 - (from_free as i64) > 0 {
                let Some(k) = i.free.iter().enumerate().min_by_key(|(_, c)| c.since).map(|(k, _)| k) else { break };
                i.free.remove(k);
                i.stats.shrunk_chunks += 1;
                from_free += cb;
            }
        }
        freed += from_free;
        if short0 - freed as i64 > 0 {
            if let Some(r) = self.reclaimer() {
                from_layers = r.reclaim_layers((short0 - freed as i64) as u64, skip);
                freed += from_layers;
            }
        }
        if short0 - freed as i64 > 0 {
            if let Some(r) = self.reclaimer() {
                from_saved = r.drop_saved((short0 - freed as i64) as u64);
                freed += from_saved;
            }
        }
        if freed > 0 {
            self.note_pressure();
            (self.log)(&format!(
                "pool: {:.2} GiB given back for an engine's host claim of {:.2} GiB ({:.2} GiB short): {:.2} GiB of free chunks, {:.2} GiB of layer copies, {:.2} GiB of saved KV",
                gib(freed), gib(bytes), gib(short0 as u64), gib(from_free), gib(from_layers), gib(from_saved)
            ));
        }
        freed
    }

    /// Up to `bytes` of chunks for `owner`, as many as are free now (maybe none); asks the next
    /// tick to grow by the rest. For layer copies, which are useful in part.
    pub fn take_some(&self, owner: &str, bytes: u64) -> Vec<(u64, OwnedFd)> {
        let cb = self.opts.chunk_bytes;
        let want = (bytes.div_ceil(cb) as usize).min(crate::protocol::MAX_CHUNKS);
        let free = self.inner.lock().unwrap().free.len();
        let n = want.min(free);
        if n < want {
            self.wanted.fetch_add((want - n) as u64 * cb, std::sync::atomic::Ordering::SeqCst);
        }
        if n == 0 {
            self.wake.notify_all();
            return Vec::new();
        }
        self.take(owner, n as u64 * cb).unwrap_or_default()
    }

    /// Held chunks dropped from the pool (closed: their pages go once no worker maps them). For
    /// what host pressure takes back: layer copies, saved KV.
    pub fn drop_held(&self, ids: &[u64]) {
        let mut i = self.inner.lock().unwrap();
        for id in ids {
            if i.held.remove(id).is_some() {
                i.stats.shrunk_chunks += 1;
            }
        }
    }

    /// Chunks back to the pool (a save replaced, a worker gone without one). They are faulted
    /// again in the background: their holder may have punched holes.
    pub fn release(&self, ids: &[u64]) {
        let mut i = self.inner.lock().unwrap();
        for id in ids {
            if let Some((_, c)) = i.held.remove(id) {
                i.free.push_back(Chunk { faulted: false, since: Instant::now(), ..c });
            }
        }
        drop(i);
        self.wake.notify_all();
    }

    /// The held chunk among `ids` whose memfd is the inode `ino` (a chunk a worker hands back).
    pub fn id_of_inode(&self, ids: &[u64], ino: u64) -> Option<u64> {
        let i = self.inner.lock().unwrap();
        ids.iter().copied().find(|id| {
            i.held.get(id).map(|(_, c)| {
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                let rc = unsafe { libc::fstat(c.fd.as_raw_fd(), &mut st) };
                rc == 0 && st.st_ino as u64 == ino
            }).unwrap_or(false)
        })
    }

    /// Duplicates of held chunks' descriptors, in the order asked (to hand to a worker).
    pub fn dup(&self, ids: &[u64]) -> Option<Vec<OwnedFd>> {
        let i = self.inner.lock().unwrap();
        ids.iter().map(|id| i.held.get(id).and_then(|(_, c)| c.fd.try_clone().ok())).collect()
    }

    pub fn stats(&self) -> PoolStats {
        let i = self.inner.lock().unwrap();
        let mut s = i.stats.clone();
        s.chunks = Self::total(&i);
        s.bytes = s.chunks as u64 * self.opts.chunk_bytes;
        s.free_faulted = i.free.iter().filter(|c| c.faulted).count();
        s.free_unfaulted = i.free.len() - s.free_faulted;
        s.held = i.held.len();
        s.held_by.clear();
        for (o, _) in i.held.values() {
            *s.held_by.entry(o.clone()).or_default() += 1;
        }
        s
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicI64, Ordering};

    const C: u64 = 64 << 10;

    fn pool(initial: u64, max: u64, avail: Arc<AtomicI64>) -> Arc<HostPool> {
        pool_with(initial, max, avail, |_| {})
    }
    fn pool_with(initial: u64, max: u64, avail: Arc<AtomicI64>, tweak: impl FnOnce(&mut PoolOpts)) -> Arc<HostPool> {
        let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let l = logs.clone();
        let mut o =
            PoolOpts {
                chunk_bytes: C,
                initial_bytes: initial * C,
                grow_watermark_bytes: 2 * C,
                grow_step_bytes: 3 * C,
                max_bytes: max * C,
                shrink_below_bytes: 4 * C,
                reserve_bytes: 10 * C,
                check: Duration::from_secs(3600),
                grow_room_bytes: 0,
                regrow_hold: Duration::ZERO,
            };
        tweak(&mut o);
        HostPool::new(
            o,
            Box::new(move || avail.load(Ordering::SeqCst)),
            Box::new(move |s| l.lock().unwrap().push(s.to_string())),
        )
    }

    fn resident(fds: &[(u64, OwnedFd)]) -> u64 {
        let f: Vec<RawFd> = fds.iter().map(|(_, f)| f.as_raw_fd()).collect();
        crate::kvsave::Chunks { fds: &f, chunk: C }.resident()
    }

    /// The bracketed value of a THP knob ("always [within_size] advise never deny force").
    fn thp_knob(path: &str) -> Option<String> {
        let t = std::fs::read_to_string(path).ok()?;
        let a = t.find('[')?;
        let b = t[a..].find(']')? + a;
        Some(t[a + 1..b].to_string())
    }

    /// Bytes of `fd`'s first `len` bytes that a fresh, 2 MiB-aligned shared mapping maps with PMDs
    /// (huge pages), after reading every page: smaps' ShmemPmdMapped (FilePmdMapped on newer kernels).
    fn pmd_mapped(fd: RawFd, len: usize) -> u64 {
        const H: usize = 2 << 20;
        unsafe {
            let raw = libc::mmap(std::ptr::null_mut(), len + H, libc::PROT_NONE,
                                 libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
            assert_ne!(raw, libc::MAP_FAILED);
            let at = ((raw as usize) + H - 1) & !(H - 1);
            let p = libc::mmap(at as *mut libc::c_void, len, libc::PROT_READ, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            assert_ne!(p, libc::MAP_FAILED);
            let mut s = 0u8;
            for o in (0..len).step_by(4096) {
                s = s.wrapping_add(std::ptr::read_volatile((at + o) as *const u8));
            }
            std::hint::black_box(s);
            let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
            let mut inside = false;
            let mut kb = 0u64;
            for l in smaps.lines() {
                if let Some((range, _)) = l.split_once(' ') {
                    if let Some((a, _)) = range.split_once('-') {
                        if let Ok(a) = usize::from_str_radix(a, 16) {
                            inside = a == at;
                            continue;
                        }
                    }
                }
                if inside && (l.starts_with("ShmemPmdMapped:") || l.starts_with("FilePmdMapped:")) {
                    kb += l.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
                }
            }
            libc::munmap(raw, len + H);
            kb << 10
        }
    }

    /// Live 2026-11-16: the 20 GiB pool had no huge pages (shmem_enabled within_size). fallocate on
    /// a memfd does try 2 MiB folios, but under defrag=madvise it never compacts, and on this
    /// fragmented host (no free order-9 blocks) nearly every one fell back (thp_file_fallback +128 of
    /// 128 for a 256 MiB chunk). A chunk is now pre-faulted through a MADV_HUGEPAGE mapping
    /// (MADV_POPULATE_WRITE), which compacts for its folios. Skipped only when shmem huge pages are
    /// off (never/deny).
    #[test]
    fn pool_chunks_are_backed_by_huge_pages() {
        let knob = thp_knob("/sys/kernel/mm/transparent_hugepage/shmem_enabled").unwrap_or_else(|| "never".into());
        if knob == "never" || knob == "deny" {
            eprintln!("skipped: shmem_enabled is {knob}");
            return;
        }
        const B: u64 = 64 << 20;
        let p = pool_with(4, 8, Arc::new(AtomicI64::new(1 << 40)), |o| {
            o.chunk_bytes = B;
            o.initial_bytes = 4 * B;
            o.max_bytes = 8 * B;
            o.grow_watermark_bytes = 0;
        });
        p.tick();
        let got = p.take("swift", 4 * B).unwrap();
        let mut huge = 0u64;
        for (_, fd) in &got {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { libc::fstat(fd.as_raw_fd(), &mut st) }, 0);
            assert_eq!(st.st_size as u64, B, "a chunk's file is its full size");
            huge += pmd_mapped(fd.as_raw_fd(), B as usize);
        }
        eprintln!("huge pages: {} of {} MiB (shmem_enabled {knob})", huge >> 20, (4 * B) >> 20);
        assert!(huge * 10 >= 4 * B * 9, "{} of {} MiB of the pool's chunks in huge pages", huge >> 20, (4 * B) >> 20);
        // A chunk the pool grows for a save (not pre-faulted) is full size too, so the save's
        // writes may get huge pages under within_size.
        let more = p.take_growing("swift", B).unwrap();
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(more[0].1.as_raw_fd(), &mut st) }, 0);
        assert_eq!(st.st_size as u64, B);
    }

    #[test]
    fn pool_fills_to_its_initial_size_pre_faulted() {
        let p = pool(6, 40, Arc::new(AtomicI64::new(1 << 40)));
        p.tick();
        let s = p.stats();
        assert_eq!((s.chunks, s.free_faulted), (6, 6), "{s:?}");
        let got = p.take("swift", 3 * C).unwrap();
        assert_eq!(got.len(), 3);
        assert!(resident(&got) >= 3 * C, "chunks handed out are pre-faulted");
    }

    #[test]
    fn pool_grows_ahead_under_the_watermark_and_never_past_max_or_host_room() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(4, 9, avail.clone());
        p.tick();
        let a = p.take("swift", 3 * C).unwrap(); // 1 faulted free left: under the 2-chunk watermark
        p.tick();
        assert_eq!(p.stats().chunks, 7, "one step of 3");
        let _b = p.take("glimmer", 4 * C).unwrap();
        p.tick();
        assert_eq!(p.stats().chunks, 9, "capped at max");
        // Host room: MemAvailable - reserve (10) - shrink-below (4) = 0 -> no growth at all.
        p.release(&a.iter().map(|x| x.0).collect::<Vec<_>>());
        let p2 = pool(1, 40, avail.clone());
        p2.tick();
        avail.store(14 * C as i64, Ordering::SeqCst);
        let _c = p2.take("x", C).unwrap();
        p2.tick();
        assert_eq!(p2.stats().chunks, 1, "{:?}", p2.stats());
        assert!(p2.take("y", C).is_none());
    }

    #[test]
    fn pool_exhaustion_refuses_all_or_nothing_and_counts_it() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(3, 3, avail);
        p.tick();
        assert!(p.take("swift", 4 * C).is_none(), "more than the pool: the caller saves to the directories");
        assert_eq!(p.stats().held, 0, "nothing half-taken");
        assert_eq!(p.stats().refused, 1);
        let all = p.take("swift", 3 * C).unwrap();
        assert!(p.take("glimmer", 1).is_none());
        p.release(&[all[0].0]);
        assert_eq!(p.take("glimmer", 1).unwrap().len(), 1);
    }

    #[test]
    fn pool_released_chunks_are_faulted_again_and_reused_in_any_order() {
        let p = pool(4, 4, Arc::new(AtomicI64::new(1 << 40)));
        p.tick();
        let a = p.take("swift", 4 * C).unwrap();
        // A worker punched a loaded record out of the second chunk.
        unsafe { libc::fallocate(a[1].1.as_raw_fd(), libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, 0, C as i64) };
        // Fragmentation is moot (one chunk size): give back 1 and 3, keep 0 and 2.
        p.release(&[a[1].0, a[3].0]);
        assert_eq!(p.stats().free_unfaulted, 2);
        p.tick();
        assert_eq!(p.stats().free_faulted, 2);
        let b = p.take("glimmer", 2 * C).unwrap();
        assert!(resident(&b) >= 2 * C);
        // A save laid across non-adjacent chunks reads back.
        let fds: Vec<RawFd> = vec![b[1].1.as_raw_fd(), a[2].1.as_raw_fd(), b[0].1.as_raw_fd()];
        let c = crate::kvsave::Chunks { fds: &fds, chunk: C };
        crate::kvsave::write_minimal(c, "glimmer", 40).unwrap();
        assert!(crate::kvsave::peek_chunks(c).complete);
        let st = p.stats();
        assert_eq!(st.held_by["swift"], 2);
        assert_eq!(st.held_by["glimmer"], 2);
    }

    #[test]
    fn pool_shrinks_free_chunks_above_the_initial_size_under_host_pressure_oldest_first() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(2, 20, avail.clone());
        p.tick();
        let a = p.take("swift", 2 * C).unwrap();
        p.tick(); // grows 3 (under the watermark)
        let b = p.take("glimmer", 3 * C).unwrap();
        p.tick(); // grows 3 more
        assert_eq!(p.stats().chunks, 8);
        p.release(&b.iter().map(|x| x.0).collect::<Vec<_>>()); // 6 free now, 3 of them newer
        p.tick();
        // Pressure: room = avail - 10 - 4 chunks = -3 chunks -> 3 dropped, never below initial (2).
        avail.store(11 * C as i64, Ordering::SeqCst);
        p.tick();
        let s = p.stats();
        assert_eq!(s.shrunk_chunks, 3, "{s:?}");
        assert_eq!(s.chunks, 5);
        // Held chunks are never dropped.
        assert_eq!(s.held, 2);
        avail.store(0, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 2, "down to the initial size, the held ones");
        drop(a);
    }

    struct Fake {
        pool: Mutex<Option<Arc<HostPool>>>,
        layers: Mutex<Vec<u64>>,
        saved: Mutex<Vec<u64>>,
        calls: Mutex<Vec<&'static str>>,
        asked: Mutex<Vec<u64>>,
        avail: Arc<AtomicI64>,
    }
    impl Reclaim for Fake {
        fn reclaim_layers(&self, need: u64, _skip: &str) -> u64 {
            self.calls.lock().unwrap().push("layers");
            self.asked.lock().unwrap().push(need);
            let ids: Vec<u64> = std::mem::take(&mut *self.layers.lock().unwrap());
            let p = self.pool.lock().unwrap().clone().unwrap();
            p.drop_held(&ids);
            // The host gets the pages back.
            self.avail.fetch_add(ids.len() as i64 * C as i64, Ordering::SeqCst);
            ids.len() as u64 * C
        }
        fn drop_saved(&self, _need: u64) -> u64 {
            self.calls.lock().unwrap().push("saved");
            let ids: Vec<u64> = std::mem::take(&mut *self.saved.lock().unwrap());
            self.pool.lock().unwrap().clone().unwrap().drop_held(&ids);
            ids.len() as u64 * C
        }
        fn stop_idle(&self) -> Option<String> {
            self.calls.lock().unwrap().push("stop");
            Some("kroma".into())
        }
    }

    fn pressured() -> (Arc<HostPool>, Arc<Fake>, Arc<AtomicI64>) {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(4, 40, avail.clone());
        p.tick();
        let saved: Vec<u64> = p.take("swift", 2 * C).unwrap().into_iter().map(|x| x.0).collect();
        let layers: Vec<u64> = p.take_some("swift:layers", 5 * C).into_iter().map(|x| x.0).collect();
        assert_eq!(layers.len(), 2, "partial: only 2 free");
        p.tick(); // grows for the rest the layers asked for (3) and the watermark
        let more: Vec<u64> = p.take_some("swift:layers", 3 * C).into_iter().map(|x| x.0).collect();
        assert_eq!(more.len(), 3, "{:?}", p.stats());
        p.tick(); // under the watermark again: 3 free chunks ahead
        assert_eq!(p.stats().free_faulted, 3, "{:?}", p.stats());
        let fake = Arc::new(Fake {
            pool: Mutex::new(Some(p.clone())),
            layers: Mutex::new([layers, more].concat()),
            saved: Mutex::new(saved),
            calls: Mutex::new(Vec::new()),
            asked: Mutex::new(Vec::new()),
            avail: avail.clone(),
        });
        let w: std::sync::Weak<dyn Reclaim> = Arc::downgrade(&(fake.clone() as Arc<dyn Reclaim>));
        p.set_reclaim(w);
        (p, fake, avail)
    }

    /// Audit 2026-11-16 §3.4. Under host pressure the pool gave up a worker's layer copies (its
    /// RAM tier for parked weights) before its own free chunks, which are only room kept ahead.
    /// Free chunks go first; layer copies only for what is still short, and the reclaimer is asked
    /// for that much, not for everything.
    #[test]
    fn pool_under_pressure_takes_free_chunks_first_then_the_layer_copies_still_needed_then_saved_kv() {
        let (p, fake, avail) = pressured();
        let free = p.stats().free_faulted as u64 + p.stats().free_unfaulted as u64;
        assert!(free >= 1, "{:?}", p.stats());
        // Mild pressure (room -1 chunk): one free chunk covers it; the layer copies stay.
        avail.store(13 * C as i64, Ordering::SeqCst);
        p.tick();
        assert!(fake.calls.lock().unwrap().is_empty(), "layer copies taken while a free chunk stood by: {:?}", fake.calls.lock().unwrap());
        assert_eq!(p.stats().held, 7, "5 layer chunks and the 2 of saved KV stay");
        assert_eq!(p.stats().shrunk_chunks, 1);
        // More than the free chunks cover (room -(free + 2) chunks): the free chunks go, and the
        // layer copies are asked for the 2 chunks still short, not for the whole shortfall.
        let free = p.stats().free_faulted as u64 + p.stats().free_unfaulted as u64;
        avail.store((14 - (free as i64 + 2)) * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(*fake.calls.lock().unwrap(), ["layers"]);
        assert_eq!(*fake.asked.lock().unwrap(), [2 * C]);
        assert_eq!(p.stats().held, 2, "the saved KV stays");
        // Severe (MemAvailable 5 < reserve 10): saved KV, then (still under the reserve, nothing
        // of the pool left) an idle worker (H4).
        avail.store(5 * C as i64, Ordering::SeqCst);
        p.tick();
        let s = p.stats();
        assert_eq!(*fake.calls.lock().unwrap(), ["layers", "layers", "saved", "stop"]);
        assert_eq!((s.chunks, s.held), (0, 0), "{s:?}");
    }

    /// The live case: "pool: 16.00 GiB given back for an engine's host claim of 0.06 GiB". A small
    /// host claim is met from free chunks; the worker's layer copies are not touched.
    #[test]
    fn pool_a_small_host_claim_takes_a_free_chunk_and_leaves_the_layer_copies() {
        let (p, fake, avail) = pressured();
        let chunks = p.stats().chunks;
        // Room is 0 (MemAvailable = reserve 10 + shrink-below 4): a claim of a quarter chunk is short.
        avail.store(14 * C as i64, Ordering::SeqCst);
        let freed = p.make_room(C / 4, "krea2");
        assert_eq!(freed, C, "one free chunk, not the layer set");
        assert!(fake.calls.lock().unwrap().is_empty(), "{:?}", fake.calls.lock().unwrap());
        assert_eq!(p.stats().chunks, chunks - 1);
        assert_eq!(p.stats().held, 7);
        // With no free chunk left the layer copies are asked for the shortfall alone.
        while p.take("x", C).is_some() {}
        let freed = p.make_room(C / 4, "krea2");
        assert_eq!(*fake.asked.lock().unwrap(), [C / 4]);
        assert!(freed >= C / 4);
    }

    /// The other half of the cycle: the pool grew back into the room it had just given up (40
    /// "pool: grew" and 11 take-backs in 50 minutes). Growth needs grow-room left over, and
    /// waits out regrow-hold after pressure took anything back.
    #[test]
    fn pool_does_not_grow_back_into_room_it_just_gave_up() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool_with(4, 40, avail.clone(), |o| {
            o.grow_room_bytes = 3 * C;
            o.regrow_hold = Duration::from_millis(300);
        });
        p.tick();
        assert_eq!(p.stats().chunks, 4);
        let _held = p.take("swift", 3 * C).unwrap(); // under the watermark: it wants to grow by 3
        // Room for one chunk and no more (MemAvailable = reserve 10 + shrink-below 4 + 1): without
        // the margin it grew by one chunk here, to the brim.
        avail.store(15 * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 4, "grew into the last chunk of room: {:?}", p.stats());
        // Room for the chunk and the margin (1 + 3): it grows, by its step (the test's
        // MemAvailable does not fall as it does).
        avail.store(18 * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 7, "{:?}", p.stats());
        // Pressure takes a free chunk back; room returns at once (a claim came and went).
        avail.store(13 * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 6, "{:?}", p.stats());
        let _more = p.take("swift", 3 * C).unwrap(); // under the watermark: it wants to grow again
        avail.store(1 << 40, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 6, "grew back at once after pressure: {:?}", p.stats());
        std::thread::sleep(Duration::from_millis(350));
        p.tick();
        assert!(p.stats().chunks > 6, "the hold is over: {:?}", p.stats());
    }

    #[test]
    fn pool_releases_free_chunks_below_the_initial_size_under_pressure() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(6, 20, avail.clone());
        p.tick();
        let held = p.take("swift", 2 * C).unwrap();
        // Pressure: MemAvailable 12 chunks, reserve 10 + shrink-below 4: room -2, so 2 free chunks
        // go, below the initial 6 (free chunks are never worth an engine's RAM).
        avail.store(12 * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 4);
        // Severe: MemAvailable (8) under the reserve (10): the rest of the free chunks go, held
        // ones never.
        avail.store(8 * C as i64, Ordering::SeqCst);
        p.tick();
        let s = p.stats();
        assert_eq!((s.chunks, s.held), (2, 2), "{s:?}");
        assert_eq!(s.shrunk_chunks, 4);
        // The fill to the initial size waits for room.
        p.tick();
        assert_eq!(p.stats().chunks, 2);
        avail.store(1 << 40, Ordering::SeqCst);
        p.tick();
        assert_eq!(p.stats().chunks, 6);
        drop(held);
    }
}
