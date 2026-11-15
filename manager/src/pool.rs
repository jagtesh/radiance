//! The manager's host-RAM allocator (docs/MANAGER.md §7.1): a pool of pre-faulted memory files
//! ("chunks") of one size. A save asks for room and gets a list of chunks, which the next start of
//! that model adopts; the list goes back to the pool when a newer save replaces it.
//!
//! The pool is general on purpose: phase 3 moves the engines' host store (parked KV, snapshots)
//! onto the same chunks (docs/MANAGER.md §12). Owners are names, not models.
//!
//! Why pre-fault: writing into fresh shmem pages runs at ~3.6 GiB/s on this host (the kernel
//! allocating and zeroing them, single-threaded in effect), into pages that already exist at
//! ~6.8 GiB/s. A chunk is faulted with fallocate (pages allocated and zeroed in the page cache);
//! the cost moves to the background, off a worker's exit.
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

fn new_chunk_fd(id: u64) -> std::io::Result<OwnedFd> {
    let name = std::ffi::CString::new(format!("radiance-pool-{id}")).unwrap();
    let fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Allocates (and zeroes) every page of the chunk.
fn fault(fd: RawFd, bytes: u64) -> bool {
    unsafe { libc::fallocate(fd, 0, 0, bytes as i64) == 0 }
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
            if self.room() < cb as i64 {
                if grown == 0 && want > 0 {
                    self.note_once("host RAM too short to grow (MemAvailable - mem-host-reserve-mib - hot-cache-pool-shrink-below-mib)");
                }
                break;
            }
            let id = {
                let mut i = self.inner.lock().unwrap();
                i.next_id += 1;
                i.next_id - 1
            };
            let Ok(fd) = new_chunk_fd(id) else { break };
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
        // hypervisor may take this guest's RAM back at any moment): layer copies first (clean), then
        // free chunks above the initial size, then, when MemAvailable is under mem-host-reserve-mib
        // itself, free chunks below it and the saved KV of stopped models, oldest first.
        if self.room() < 0 {
            if let Some(r) = self.reclaimer() {
                let freed = r.reclaim_layers((-self.room()) as u64, "");
                if freed > 0 {
                    (self.log)(&format!("pool: host RAM short: {:.2} GiB of layer copies taken back (rung H0)", gib(freed)));
                }
            }
        }
        if self.room() < 0 {
            let avail = (self.avail)();
            // Free chunks are room kept ahead for saves and layer copies, never worth an engine:
            // under pressure they go, below the initial size too (krea2 was OOM-killed beside
            // 14 GiB of free chunks the old floor kept). The pool grows back once room allows.
            let floor = 0u64;
            let severe = avail >= 0 && (avail as u64) < self.opts.reserve_bytes;
            let mut dropped = 0u64;
            let mut i = self.inner.lock().unwrap();
            let before = Self::total(&i) as u64 * cb;
            while (self.room() + (dropped * cb) as i64) < 0 && (Self::total(&i) as u64) * cb > floor {
                let Some(k) = i.free.iter().enumerate().min_by_key(|(_, c)| c.since).map(|(k, _)| k) else { break };
                i.free.remove(k);
                i.stats.shrunk_chunks += 1;
                dropped += 1;
            }
            let total = Self::total(&i) as u64 * cb;
            drop(i);
            if dropped > 0 {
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
            if severe && self.room() < 0 {
                if let Some(r) = self.reclaimer() {
                    let freed = r.drop_saved((-self.room()) as u64);
                    if freed > 0 {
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

    /// Room for an engine's host allocation of `bytes` (a host claim, docs/MANAGER.md §7.2), made
    /// now, before the engine allocates: layer copies of other workers first, then free chunks
    /// (below the initial size too: an engine needs the RAM now), then saved KV of stopped models.
    /// Returns the bytes given back.
    pub fn make_room(&self, bytes: u64, skip: &str) -> u64 {
        let cb = self.opts.chunk_bytes;
        let short = |me: &HostPool| bytes as i64 - me.room();
        let mut freed = 0u64;
        if short(self) <= 0 {
            return 0;
        }
        if let Some(r) = self.reclaimer() {
            freed += r.reclaim_layers(short(self).max(0) as u64, skip);
        }
        if short(self) > 0 {
            let mut i = self.inner.lock().unwrap();
            let mut dropped = 0u64;
            while short(self) - (dropped * cb) as i64 > 0 {
                let Some(k) = i.free.iter().enumerate().min_by_key(|(_, c)| c.since).map(|(k, _)| k) else { break };
                i.free.remove(k);
                i.stats.shrunk_chunks += 1;
                dropped += 1;
            }
            freed += dropped * cb;
        }
        if short(self) > 0 {
            if let Some(r) = self.reclaimer() {
                freed += r.drop_saved(short(self).max(0) as u64);
            }
        }
        if freed > 0 {
            (self.log)(&format!("pool: {:.2} GiB given back for an engine's host claim of {:.2} GiB", gib(freed), gib(bytes)));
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
        let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let l = logs.clone();
        HostPool::new(
            PoolOpts {
                chunk_bytes: C,
                initial_bytes: initial * C,
                grow_watermark_bytes: 2 * C,
                grow_step_bytes: 3 * C,
                max_bytes: max * C,
                shrink_below_bytes: 4 * C,
                reserve_bytes: 10 * C,
                check: Duration::from_secs(3600),
            },
            Box::new(move || avail.load(Ordering::SeqCst)),
            Box::new(move |s| l.lock().unwrap().push(s.to_string())),
        )
    }

    fn resident(fds: &[(u64, OwnedFd)]) -> u64 {
        let f: Vec<RawFd> = fds.iter().map(|(_, f)| f.as_raw_fd()).collect();
        crate::kvsave::Chunks { fds: &f, chunk: C }.resident()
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
        avail: Arc<AtomicI64>,
    }
    impl Reclaim for Fake {
        fn reclaim_layers(&self, _need: u64, _skip: &str) -> u64 {
            self.calls.lock().unwrap().push("layers");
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

    #[test]
    fn pool_under_pressure_takes_layer_copies_first_then_free_chunks_then_saved_kv() {
        let avail = Arc::new(AtomicI64::new(1 << 40));
        let p = pool(4, 40, avail.clone());
        p.tick();
        let saved: Vec<u64> = p.take("swift", 2 * C).unwrap().into_iter().map(|x| x.0).collect();
        let layers: Vec<u64> = p.take_some("swift:layers", 5 * C).into_iter().map(|x| x.0).collect();
        assert_eq!(layers.len(), 2, "partial: only 2 free");
        p.tick(); // grows for the rest the layers asked for (3) and the watermark
        let more: Vec<u64> = p.take_some("swift:layers", 3 * C).into_iter().map(|x| x.0).collect();
        assert_eq!(more.len(), 3, "{:?}", p.stats());
        let fake = Arc::new(Fake {
            pool: Mutex::new(Some(p.clone())),
            layers: Mutex::new([layers, more].concat()),
            saved: Mutex::new(saved),
            calls: Mutex::new(Vec::new()),
            avail: avail.clone(),
        });
        let w: std::sync::Weak<dyn Reclaim> = Arc::downgrade(&(fake.clone() as Arc<dyn Reclaim>));
        p.set_reclaim(w);
        // Mild pressure (room -1 chunk): layer copies give back 5, enough; nothing else goes.
        avail.store(13 * C as i64, Ordering::SeqCst);
        p.tick();
        assert_eq!(*fake.calls.lock().unwrap(), ["layers"]);
        assert_eq!(p.stats().held, 2, "the saved KV stays");
        // Severe (MemAvailable 5 < reserve 10): free chunks, below the initial size too, then saved
        // KV, then (still under the reserve, nothing of the pool left) an idle worker (H4).
        avail.store(5 * C as i64, Ordering::SeqCst);
        p.tick();
        let s = p.stats();
        assert_eq!(*fake.calls.lock().unwrap(), ["layers", "layers", "saved", "stop"]);
        assert_eq!((s.chunks, s.held), (0, 0), "{s:?}");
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
