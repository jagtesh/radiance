//! Workers and their life cycle (docs/MANAGER.md §2, §5-§9): starting on demand, holding requests
//! while a worker starts, stopping, the hot-cache handoff at exit, reload and rolling restart.

use crate::config::{self, Config};
use crate::kvsave::{self, Peek};
use crate::logs::Logs;
use crate::pool::{HostPool, PoolOpts, Reclaim};
use crate::protocol::*;
use crate::resolve::{self, Resolved};
use crate::routing::Routes;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::{oneshot, watch, Notify};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Stopped,
    Starting,
    Ready,
    Stopping,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ExitInfo {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    pub unix_s: u64,
    pub after_s: f64,
}

pub struct Inner {
    pub state: State,
    pub pid: Option<u32>,
    pub port: u16,
    pub started: Option<Instant>,
    pub ready_s: Option<f64>,
    pub in_flight: usize,
    pub held: usize,
    pub demand_epoch: u64,
    /// When its last request finished (rung H4 stops the least recently used idle worker).
    pub last_done: Option<Instant>,
    /// Phase 3c: yielding for a claim the manager arbitrates (its id): new requests are held here
    /// while the running ones finish, so the engine can be parked or stopped (§3.5).
    pub yielding: Option<String>,
    /// Claims this worker sent that wait for the arbiter (a yielding engine waiting on one of its
    /// own cannot drain).
    pub claims_waiting: usize,
    pub starts: u64,
    pub gen: u64,
    pub last_exit: Option<ExitInfo>,
    pub failure: Option<(String, Instant)>,
    /// Starts in a row that ended with the worker unable to bind its port, and the ports to leave
    /// out: such a start is tried again (the same port once, then others) before a request is refused.
    pub bind_failures: u8,
    pub avoid_ports: Vec<u16>,
    pub resolved: Result<Resolved, String>,
    pub running_fp: Option<String>,
    pub pending_restart: bool,
    pub retire: bool,
    /// The model's hot cache: the pool chunks holding its last complete save, in order, and the
    /// chunks the running worker was given to save into.
    pub adopt: Vec<u64>,
    pub save: Vec<u64>,
    /// The running worker's exit save was refused chunks: it went to the directories, newer than
    /// `adopt`, which is dropped at the exit.
    pub saved_elsewhere: bool,
    /// Pool chunks holding the running worker's RAM copies of parked layers (§7.2).
    pub layers: Vec<u64>,
    /// Pool chunks holding the running worker's host-store segments (phase 3d).
    pub store: Vec<u64>,
    /// RECLAIM orders waiting for their RECLAIMED: id -> reply.
    pub reclaims: BTreeMap<u64, std::sync::mpsc::Sender<u64>>,
    /// The worker's extents as it last pushed them (phase 3b), and when.
    pub view: Option<(crate::policy::EngineView, Instant)>,
    /// The manager's end of the running worker's control socket.
    pub control: Option<OwnedFd>,
    /// The pressure level last told to this worker on that socket (None: not yet).
    pub pressure_sent: Option<&'static str>,
    pub last_save: Option<Peek>,
    pub use_: String,
    /// When the stop under way escalates to SIGKILL: set by the stop that sent SIGTERM, shared by
    /// every later stop of the same process (none signals again or moves it), cleared at its exit.
    pub stop_deadline: Option<tokio::time::Instant>,
    pub stop_killed: bool,
    /// The running worker's VRAM ledger prefix, captured at its start (Manager::vram_prefix).
    pub vram_prefix: Option<String>,
}

pub struct Worker {
    pub name: Arc<str>,
    pub slot: u16,
    pub inner: Mutex<Inner>,
    pub changed: watch::Sender<u64>,
}

impl Worker {
    pub(crate) fn bump(&self) {
        self.changed.send_modify(|v| *v += 1);
    }
    pub fn state(&self) -> State {
        self.inner.lock().unwrap().state
    }
}

/// Why a request was not passed to its worker.
#[derive(Debug)]
pub enum Refusal {
    /// 429: the worker's limit.
    Busy(usize),
    /// 503 with Retry-After.
    Unavailable(String),
    /// 409: a path that never starts a worker, and it is stopped.
    NotRunning,
    /// The client left while it was held.
    Gone,
}

/// A request's place in its worker's limit; released on drop.
pub struct Lease {
    mgr: Arc<Manager>,
    w: Arc<Worker>,
    held: bool,
    pub port: u16,
    pub(crate) pid: Option<u32>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let idle_restart = {
            let mut i = self.w.inner.lock().unwrap();
            i.in_flight -= 1;
            if i.in_flight == 0 { i.demand_epoch = i.demand_epoch.wrapping_add(1); }
            i.last_done = Some(Instant::now());
            if self.held {
                i.held -= 1;
            }
            i.in_flight == 0 && (i.pending_restart || i.retire) && i.state == State::Ready
        };
        if idle_restart {
            let (m, w) = (self.mgr.clone(), self.w.clone());
            tokio::spawn(async move { m.apply_pending(w).await });
        }
    }
}

/// Signals that a client connection is gone (docs/MANAGER.md §4: disconnects propagate).
#[derive(Default)]
pub struct Gone {
    flag: std::sync::atomic::AtomicBool,
    notify: Notify,
}

impl Gone {
    pub fn set(&self) {
        self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
        self.notify.notify_waiters();
    }
    pub fn is_set(&self) -> bool {
        self.flag.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub async fn wait(&self) {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.is_set() {
                return;
            }
            n.await;
        }
    }
}

struct SpawnReq {
    cmd: Command,
    reply: oneshot::Sender<std::io::Result<Child>>,
}

pub struct Manager {
    pub(crate) experiments: crate::experiments::Locks,
    pub mcp: Arc<radiance_mcp::Service>,
    pub cfg: RwLock<Arc<Config>>,
    pub routes: RwLock<Arc<Routes>>,
    pub workers: RwLock<BTreeMap<String, Arc<Worker>>>,
    pub logs: Arc<Logs>,
    pub binary: PathBuf,
    pub radiance_home: PathBuf,
    pub protocol_error: RwLock<Option<String>>,
    pub started_unix: u64,
    spawner: Mutex<mpsc::Sender<SpawnReq>>,
    me: Arc<str>,
    pub shutting_down: std::sync::atomic::AtomicBool,
    /// The host-RAM pool behind the hot cache (hot-cache on).
    pressure_history: Mutex<std::collections::VecDeque<(Instant, String)>>,
    host_pending: Arc<Mutex<u64>>,
    host_reserve: std::sync::OnceLock<u64>,
    pub pool: std::sync::OnceLock<Arc<HostPool>>,
    /// Claims being arbitrated now, and those past their rounds and still short (the pressure level).
    pub claims_arbitrating: std::sync::atomic::AtomicI64,
    pub claims_short: std::sync::atomic::AtomicI64,
    /// Orders sent to workers, by (kind, result), and the VRAM their park replies reported freed
    /// (/metrics).
    pub orders: Mutex<BTreeMap<(String, String), u64>>,
    pub park_freed: std::sync::atomic::AtomicI64,
    /// The pressure level last measured for each card (by its sysfs path; "" the first card).
    pub pressure: Mutex<BTreeMap<String, String>>,
    pub rolling: std::sync::atomic::AtomicBool,
    /// Phase 3c: one VRAM claim arbitrated at a time; claims granted and not committed (Q).
    pub arb_lock: Mutex<()>,
    /// Grants not yet seen on the card: id -> (bytes, when, worker, the card's free VRAM then,
    /// a startup claim's).
    pub grants: Mutex<BTreeMap<String, crate::arbiter::Grant>>,
    /// Claims arbitrated: granted, refused.
    pub arb_stats: Mutex<(u64, u64)>,
    /// The runtime, for stops ordered from the pool's thread (rung H4).
    pub rt: std::sync::OnceLock<tokio::runtime::Handle>,
    weak: std::sync::OnceLock<std::sync::Weak<Manager>>,
    /// Phase 3e: the VRAM blocks the manager owns (vram-blocks on), started at the first ask.
    pub vram: Mutex<Option<crate::vram::Ledger>>,
    pub vram_error: Mutex<Option<String>>,
    /// What each engine reported of itself once ready (its /v1/models card: `context_length` from
    /// max_model_len), shown on /v1/models; kept in model-meta-file across manager restarts.
    pub meta: Mutex<BTreeMap<String, serde_json::Map<String, serde_json::Value>>>,
}

const GIB: f64 = (1u64 << 30) as f64;

/// Child-side descriptor remapping. All storage is allocated before fork. Stage above the
/// destination range (not a magic high FD), so inherited chunks work under ordinary RLIMIT_NOFILE
/// limits and a source can safely sit on another destination. Only async-signal-safe syscalls.
unsafe fn remap_worker_fds(moves: &[(RawFd, RawFd)], high: &mut [RawFd]) -> std::io::Result<()> {
    let floor = moves.iter().map(|(_, dst)| *dst).max().unwrap_or(2).checked_add(1)
        .ok_or_else(|| std::io::Error::from_raw_os_error(libc::EINVAL))?;
    for (k, (src, _)) in moves.iter().enumerate() {
        high[k] = libc::fcntl(*src, libc::F_DUPFD_CLOEXEC, floor);
        if high[k] < 0 { return Err(std::io::Error::last_os_error()); }
    }
    for (k, (_, dst)) in moves.iter().enumerate() {
        if libc::dup2(high[k], *dst) < 0 { return Err(std::io::Error::last_os_error()); }
    }
    for fd in high.iter() { libc::close(*fd); }
    Ok(())
}

/// calib.json from the worker's resolved --mem-calib, over the defaults key by key (calib.cpp load).
pub(crate) fn load_calib(r: &Resolved) -> crate::policy::Calib {
    let mut c = crate::policy::Calib::default();
    let Some(path) = r.get("--mem-calib") else { return c };
    let Ok(t) = std::fs::read_to_string(path) else { return c };
    let Ok(j) = serde_json::from_str::<serde_json::Value>(&t) else { return c };
    let num = |k: &str| j.get(k).and_then(|v| v.as_f64()).filter(|v| *v > 0.0);
    if let Some(v) = num("h2d_bps") { c.h2d_bps = v as i64 }
    if let Some(v) = num("d2h_bps") { c.d2h_bps = v as i64 }
    if let Some(v) = num("file_to_vram_bps") { c.file_to_vram_bps = v as i64 }
    if let Some(v) = num("container_to_vram_bps") { c.container_to_vram_bps = v as i64 }
    if let Some(v) = num("commit_us_per_gib") { c.commit_us_per_gib = v }
    if let Some(v) = num("map_call_us") { c.map_call_us = v }
    if let Some(f) = j.get("restore_fixed_us") {
        for (k, name) in ["None", "HostStore", "SpillFile", "LayoutCache", "Container", "Rebuild"].iter().enumerate() {
            if let Some(v) = f.get(*name).and_then(|v| v.as_f64()).filter(|v| *v > 0.0) {
                c.restore_fixed_us[k] = v as i64;
            }
        }
    }
    c
}

/// calib.json's free_credit_ms (decommit until sysfs shows it free), default 200.
pub(crate) fn calib_free_credit_ms(r: &Resolved) -> f64 {
    r.get("--mem-calib")
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|j| j.get("free_credit_ms").and_then(|v| v.as_f64()))
        .filter(|v| *v > 0.0)
        .unwrap_or(200.0)
}

/// The ladder's tunables: `[manager]` keys (docs/MANAGER.md §14).
pub(crate) fn params_of(m: &crate::config::Values) -> crate::policy::Params {
    crate::policy::Params {
        hold_min_s: m.int("mem-hold-min-ms") as f64 / 1000.0,
        hold_multiple: m.float("mem-hold-restore-multiple"),
        score_epsilon_s: m.int("mem-score-epsilon-ms") as f64 / 1000.0,
    }
}

impl Reclaim for Manager {
    /// Layer copies for `need` bytes, the set that fits best: the smallest set that covers what is
    /// still needed on its own, or, when none does, the largest (then the same again for the rest).
    /// A worker's copies go whole (the engine drops the set), so the choice of worker is what
    /// keeps a small need from costing the largest set (audit 2026-11-16 §3.4).
    fn reclaim_layers(&self, need: u64, skip: &str) -> u64 {
        let cb = self.pool.get().map(|p| p.opts.chunk_bytes).unwrap_or(0);
        let mut ws: Vec<(u64, Arc<Worker>)> = self
            .workers
            .read()
            .unwrap()
            .values()
            .filter(|w| &*w.name != skip)
            .map(|w| (w.inner.lock().unwrap().layers.len() as u64 * cb, w.clone()))
            .filter(|(b, _)| *b > 0)
            .collect();
        ws.sort_by_key(|x| x.0);
        let mut freed = 0;
        while freed < need && !ws.is_empty() {
            let left = need - freed;
            let k = ws.iter().position(|(b, _)| *b >= left).unwrap_or(ws.len() - 1);
            let (_, w) = ws.remove(k);
            freed += self.reclaim_from(&w, Duration::from_secs(3));
        }
        if freed < need {
            // Host-store segments (parked KV in pool chunks), the workers holding the most first.
            let mut ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().filter(|w| &*w.name != skip).cloned().collect();
            ws.sort_by_key(|w| std::cmp::Reverse(w.inner.lock().unwrap().store.len()));
            for w in ws {
                if freed >= need {
                    break;
                }
                freed += self.reclaim_store(&w, Duration::from_secs(3));
            }
        }
        freed
    }

    /// Rung H4: the least recently used Ready worker with nothing in flight, stopped (it saves).
    fn stop_idle(&self) -> Option<String> {
        let rt = self.rt.get()?.clone();
        let ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
        let w = ws.into_iter()
            .filter(|w| { let i = w.inner.lock().unwrap(); i.state == State::Ready && i.in_flight == 0 && i.yielding.is_none() })
            .min_by_key(|w| w.inner.lock().unwrap().last_done)?;
        let mgr = self.weak.get()?.upgrade()?;
        let w2 = w.clone();
        rt.spawn(async move { mgr.stop(&w2, "host RAM short (rung H4)").await });
        Some(w.name.to_string())
    }

    /// Saved KV of stopped models, oldest save first: their next start prefills.
    fn drop_saved(&self, need: u64) -> u64 {
        let Some(pool) = self.pool.get() else { return 0 };
        let mut ws: Vec<(u64, Arc<Worker>)> = self
            .workers
            .read()
            .unwrap()
            .values()
            .filter_map(|w| {
                let i = w.inner.lock().unwrap();
                (i.state == State::Stopped && !i.adopt.is_empty())
                    .then(|| (i.last_save.as_ref().map(|p| p.created_unix_ns).unwrap_or(0), w.clone()))
            })
            .collect();
        ws.sort_by_key(|x| x.0);
        let mut freed = 0;
        for (_, w) in ws {
            if freed >= need {
                break;
            }
            let ids = std::mem::take(&mut w.inner.lock().unwrap().adopt);
            pool.drop_held(&ids);
            let b = ids.len() as u64 * pool.opts.chunk_bytes;
            freed += b;
            self.logs.line(&w.name, &format!("[manager] hot cache dropped: {:.2} GiB (host RAM short); its next start prefills", b as f64 / GIB));
        }
        freed
    }
}

/// One message with descriptors attached (SCM_RIGHTS); best effort, the worker times out otherwise.
/// recv on a control socket, the descriptors attached (SCM_RIGHTS) queued on `fds`.
fn recv_with_fds(sock: RawFd, buf: &mut [u8], fds: &mut std::collections::VecDeque<OwnedFd>) -> isize {
    use std::os::fd::FromRawFd;
    unsafe {
        let mut ctl = vec![0u8; libc::CMSG_SPACE((16 * std::mem::size_of::<RawFd>()) as u32) as usize];
        let mut iov = libc::iovec { iov_base: buf.as_mut_ptr() as *mut libc::c_void, iov_len: buf.len() };
        let mut m: libc::msghdr = std::mem::zeroed();
        m.msg_iov = &mut iov;
        m.msg_iovlen = 1;
        m.msg_control = ctl.as_mut_ptr() as *mut libc::c_void;
        m.msg_controllen = ctl.len() as _;
        let n = libc::recvmsg(sock, &mut m, libc::MSG_CMSG_CLOEXEC);
        if n > 0 {
            let mut c = libc::CMSG_FIRSTHDR(&m);
            while !c.is_null() {
                if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                    let k = ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / std::mem::size_of::<RawFd>();
                    let p = libc::CMSG_DATA(c) as *const RawFd;
                    for q in 0..k {
                        fds.push_back(OwnedFd::from_raw_fd(*p.add(q)));
                    }
                }
                c = libc::CMSG_NXTHDR(&m, c);
            }
        }
        n
    }
}

fn send_fds(sock: RawFd, data: &[u8], fds: &[RawFd]) {
    unsafe {
        let mut iov = libc::iovec { iov_base: data.as_ptr() as *mut libc::c_void, iov_len: data.len() };
        let space = libc::CMSG_SPACE((fds.len() * std::mem::size_of::<RawFd>()) as u32) as usize;
        let mut ctl = vec![0u8; space.max(1)];
        let mut msg: libc::msghdr = std::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        if !fds.is_empty() {
            msg.msg_control = ctl.as_mut_ptr() as *mut libc::c_void;
            msg.msg_controllen = space as _;
            let c = libc::CMSG_FIRSTHDR(&msg);
            (*c).cmsg_level = libc::SOL_SOCKET;
            (*c).cmsg_type = libc::SCM_RIGHTS;
            (*c).cmsg_len = libc::CMSG_LEN((fds.len() * std::mem::size_of::<RawFd>()) as u32) as _;
            std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(c) as *mut RawFd, fds.len());
        }
        libc::sendmsg(sock, &msg, libc::MSG_NOSIGNAL);
    }
}

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

/// The engine and RADIANCE_HOME: the options, else beside this executable (build/bin/).
pub fn worker_paths(cfg: &Config) -> (PathBuf, PathBuf) {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("radiance-manager"));
    // A rebuilt binary leaves "(deleted)" on the old one's link: the path is what we want.
    let exe = PathBuf::from(exe.to_string_lossy().trim_end_matches(" (deleted)"));
    let bin_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let binary = cfg.path_opt("worker-binary").unwrap_or_else(|| bin_dir.join("radiance"));
    let home = cfg
        .path_opt("radiance-home")
        .unwrap_or_else(|| bin_dir.parent().map(|p| p.join("radiance_home")).unwrap_or_default());
    (binary, home)
}

/// Resolves every model's options through the engine, in parallel.
pub fn resolve_all(binary: &Path, cfg: &Config) -> BTreeMap<String, Result<Resolved, String>> {
    let path = cfg.path.clone();
    std::thread::scope(|s| {
        let hs: Vec<_> = cfg
            .models
            .iter()
            .map(|m| {
                let (b, p, n) = (binary.to_path_buf(), path.clone(), m.name.clone());
                (m.name.clone(), s.spawn(move || resolve::resolve(&b, &p, &n)))
            })
            .collect();
        hs.into_iter().map(|(n, h)| (n, h.join().unwrap())).collect()
    })
}

impl Manager {
    pub fn new(cfg: Config, logs: Arc<Logs>) -> Arc<Manager> {
        let (binary, radiance_home) = worker_paths(&cfg);
        // Every fork happens on this one thread for the process's life: PR_SET_PDEATHSIG fires
        // when the thread that forked exits, not the process.
        let (tx, rx) = mpsc::channel::<SpawnReq>();
        std::thread::Builder::new()
            .name("spawner".into())
            .spawn(move || {
                for mut r in rx {
                    let _ = r.reply.send(r.cmd.spawn());
                }
            })
            .unwrap();
        let mcp = Arc::new(radiance_mcp::Service::new(cfg.manager.int("mcp-max-jobs") as usize));
        let m = Arc::new(Manager {
            experiments: Default::default(),
            mcp,
            routes: RwLock::new(Arc::new(Routes::new(&cfg))),
            cfg: RwLock::new(Arc::new(cfg)),
            workers: RwLock::new(BTreeMap::new()),
            logs,
            binary,
            radiance_home,
            protocol_error: RwLock::new(None),
            started_unix: now_unix(),
            spawner: Mutex::new(tx),
            me: "manager".into(),
            shutting_down: false.into(),
            pressure_history: Default::default(),
            host_pending: Default::default(),
            host_reserve: Default::default(),
            pool: std::sync::OnceLock::new(),
            claims_arbitrating: Default::default(),
            claims_short: Default::default(),
            orders: Mutex::new(BTreeMap::new()),
            park_freed: Default::default(),
            pressure: Mutex::new(BTreeMap::new()),
            rolling: false.into(),
            arb_lock: Mutex::new(()),
            grants: Mutex::new(BTreeMap::new()),
            arb_stats: Mutex::new((0, 0)),
            rt: std::sync::OnceLock::new(),
            weak: std::sync::OnceLock::new(),
            vram: Mutex::new(None),
            vram_error: Mutex::new(None),
            meta: Mutex::new(BTreeMap::new()),
        });
        *m.meta.lock().unwrap() = m.load_meta();
        m
    }

    /// model-meta-file as last written; empty when unset, missing or unreadable.
    fn load_meta(&self) -> BTreeMap<String, serde_json::Map<String, serde_json::Value>> {
        let Some(p) = self.cfg().path_opt("model-meta-file") else { return BTreeMap::new() };
        std::fs::read(&p)
            .ok()
            .and_then(|b| serde_json::from_slice::<BTreeMap<String, serde_json::Map<String, serde_json::Value>>>(&b).ok())
            .unwrap_or_default()
    }

    /// A ready worker's own card (GET /v1/models): its context length, as llama-swap read it,
    /// for /v1/models; written to model-meta-file when it changed.
    pub async fn learn_meta(self: &Arc<Self>, name: &str, port: u16) {
        let Some(v) = get_json(port, "/v1/models").await else { return };
        let Some(len) = v["data"].as_array().and_then(|d| d.first()).and_then(|c| c["max_model_len"].as_i64()) else { return };
        if len <= 0 {
            return;
        }
        let snapshot = {
            let mut meta = self.meta.lock().unwrap();
            let e = meta.entry(name.to_string()).or_default();
            if e.get("context_length").and_then(|x| x.as_i64()) == Some(len) {
                return;
            }
            e.insert("context_length".into(), len.into());
            meta.clone()
        };
        if let Some(p) = self.cfg().path_opt("model-meta-file") {
            let tmp = p.with_extension("tmp");
            let r = std::fs::write(&tmp, serde_json::to_vec_pretty(&snapshot).unwrap()).and_then(|_| std::fs::rename(&tmp, &p));
            if let Err(e) = r {
                self.log(&format!("model-meta-file {}: {e}", p.display()));
            }
        }
    }

    pub fn log(&self, text: &str) {
        self.logs.line(&self.me, text);
    }

    pub fn cfg(&self) -> Arc<Config> {
        self.cfg.read().unwrap().clone()
    }
    pub fn routes(&self) -> Arc<Routes> {
        self.routes.read().unwrap().clone()
    }
    pub fn worker(&self, name: &str) -> Option<Arc<Worker>> {
        self.workers.read().unwrap().get(name).cloned()
    }

    /// The registry for `cfg`, with each model's resolved options (startup and reload).
    pub fn install(self: &Arc<Self>, cfg: Config, resolved: BTreeMap<String, Result<Resolved, String>>) {
        let mut ws = self.workers.write().unwrap();
        let names: Vec<String> = cfg.models.iter().map(|m| m.name.clone()).collect();
        for (k, w) in ws.iter() {
            if !names.contains(k) {
                let mut i = w.inner.lock().unwrap();
                i.retire = true;
                if i.state == State::Ready && i.in_flight == 0 {
                    drop(i);
                    let (m, w) = (self.clone(), w.clone());
                    tokio::spawn(async move { m.apply_pending(w).await });
                }
            }
        }
        for (slot, m) in cfg.models.iter().enumerate() {
            let r = resolved.get(&m.name).cloned().unwrap_or_else(|| Err("not resolved".into()));
            if let Some(w) = ws.get(&m.name) {
                let mut i = w.inner.lock().unwrap();
                i.retire = false;
                i.use_ = m.use_.clone();
                let new_fp = r.as_ref().ok().map(|x| x.fingerprint.clone());
                let running = matches!(i.state, State::Ready | State::Starting);
                if running && new_fp.is_some() && i.running_fp != new_fp {
                    i.pending_restart = true;
                    self.logs.line(&w.name, "[manager] options changed: restart when idle");
                }
                i.resolved = r;
                let go = i.pending_restart && i.in_flight == 0 && i.state == State::Ready;
                drop(i);
                if go {
                    let (mm, ww) = (self.clone(), w.clone());
                    tokio::spawn(async move { mm.apply_pending(ww).await });
                }
                continue;
            }
            let (tx, _) = watch::channel(0u64);
            let w = Arc::new(Worker {
                name: m.name.as_str().into(),
                slot: slot as u16,
                inner: Mutex::new(Inner {
                    state: State::Stopped,
                    pid: None,
                    port: 0,
                    started: None,
                    ready_s: None,
                    in_flight: 0,
                    last_done: None,
                    yielding: None,
                    claims_waiting: 0,
                    held: 0,
                    demand_epoch: 0,
                    starts: 0,
                    gen: 0,
                    last_exit: None,
                    failure: None,
                    resolved: r,
                    running_fp: None,
                    pending_restart: false,
                    bind_failures: 0,
                    avoid_ports: Vec::new(),
                    retire: false,
                    adopt: Vec::new(),
                    saved_elsewhere: false,
                    save: Vec::new(),
                    layers: Vec::new(),
                    store: Vec::new(),
                    reclaims: BTreeMap::new(),
                    view: None,
                    control: None,
                    pressure_sent: None,
                    last_save: None,
                    stop_deadline: None,
                    stop_killed: false,
                    vram_prefix: None,
                    use_: m.use_.clone(),
                }),
                changed: tx,
            });
            ws.insert(m.name.clone(), w);
        }
        drop(ws);
        self.logs.set_cap(cfg.manager.int("log-ring-lines") as usize);
        *self.routes.write().unwrap() = Arc::new(Routes::new(&cfg));
        *self.cfg.write().unwrap() = Arc::new(cfg);
    }

    /// Re-reads the configuration (SIGHUP, POST /manager/reload). A configuration that does not
    /// load, or a model that does not resolve, refuses the whole reload.
    pub async fn reload(self: &Arc<Self>) -> Result<String, String> {
        let path = self.cfg().path.clone();
        let me = self.clone();
        let (cfg, resolved, proto) = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let cfg = config::load(&path)?;
            let proto = resolve::check_protocol(&me.binary).err();
            let resolved = resolve_all(&me.binary, &cfg);
            Ok((cfg, resolved, proto))
        })
        .await
        .map_err(|e| e.to_string())??;
        if let Some((n, Err(e))) = resolved.iter().find(|(_, r)| r.is_err()) {
            return Err(format!("{n}: {e}"));
        }
        *self.protocol_error.write().unwrap() = proto.clone();
        let before: BTreeMap<String, Option<String>> = self
            .workers
            .read()
            .unwrap()
            .iter()
            .map(|(k, w)| (k.clone(), w.inner.lock().unwrap().running_fp.clone()))
            .collect();
        let n = cfg.models.len();
        let warnings = cfg.warnings.clone();
        self.install(cfg, resolved.clone());
        let mut changed = Vec::new();
        for (k, r) in &resolved {
            if let (Some(Some(fp)), Ok(r)) = (before.get(k), r) {
                if *fp != r.fingerprint {
                    changed.push(k.clone());
                }
            }
        }
        let msg = format!(
            "reloaded: {n} models; restart when idle: {}{}{}",
            if changed.is_empty() { "none".to_string() } else { changed.join(", ") },
            proto.map(|p| format!("; {p}")).unwrap_or_default(),
            warnings.iter().map(|w| format!("; warning: {w}")).collect::<String>()
        );
        self.log(&msg);
        Ok(msg)
    }

    fn limit(&self, w: &Worker, i: &Inner) -> usize {
        let cfg = self.cfg();
        let fixed = cfg.model(&w.name).map(|m| m.opts.int("max-in-flight")).unwrap_or(0);
        if fixed > 0 {
            return fixed as usize;
        }
        i.resolved.as_ref().map(|r| r.limit).unwrap_or(1)
    }

    /// A place in `w`'s limit and its port once it is ready: holds while it starts or stops,
    /// starting it when allowed. Bounded by hold-timeout-s, and by the client staying.
    pub async fn acquire(self: &Arc<Self>, w: &Arc<Worker>, allow_start: bool, gone: &Gone) -> Result<Lease, Refusal> {
        let cfg = self.cfg();
        let hold = Duration::from_secs(cfg.manager.int("hold-timeout-s") as u64);
        let backoff = Duration::from_secs(cfg.manager.int("start-failure-backoff-s") as u64);
        let mut lease = {
            let mut i = w.inner.lock().unwrap();
            let limit = self.limit(w, &i);
            if i.in_flight >= limit {
                return Err(Refusal::Busy(limit));
            }
            i.in_flight += 1;
            Lease { mgr: self.clone(), w: w.clone(), held: false, port: 0, pid: None }
        };
        let deadline = tokio::time::Instant::now() + hold;
        loop {
            let mut rx = w.changed.subscribe();
            {
                let mut i = w.inner.lock().unwrap();
                match i.state {
                    // Yielding (3c): held like a start, until the claim is served or the yield ends.
                    State::Ready if i.yielding.is_some() => {}
                    State::Ready => {
                        if lease.held {
                            i.held -= 1;
                            lease.held = false;
                        }
                        lease.port = i.port;
                        lease.pid = i.pid;
                        return Ok(lease);
                    }
                    State::Stopped => {
                        if self.shutting_down.load(std::sync::atomic::Ordering::SeqCst) {
                            return Err(Refusal::Unavailable("the manager is stopping".into()));
                        }
                        if let Err(e) = &i.resolved {
                            return Err(Refusal::Unavailable(format!("configuration error: {e}")));
                        }
                        if let Some(p) = self.protocol_error.read().unwrap().clone() {
                            return Err(Refusal::Unavailable(p));
                        }
                        if let Some((why, at)) = &i.failure {
                            if at.elapsed() < backoff {
                                return Err(Refusal::Unavailable(format!("{} failed to start: {why}", w.name)));
                            }
                        }
                        let starts_ok = cfg.model(&w.name).map(|m| m.opts.on("start-requests")).unwrap_or(true);
                        if !allow_start {
                            return Err(Refusal::NotRunning);
                        }
                        if !starts_ok {
                            return Err(Refusal::Unavailable(format!(
                                "{} is not running and starts only by POST /manager/start",
                                w.name
                            )));
                        }
                        i.state = State::Starting;
                        drop(i);
                        w.bump();
                        let (m, ww) = (self.clone(), w.clone());
                        tokio::spawn(async move { m.start(ww).await });
                        i = w.inner.lock().unwrap();
                    }
                    State::Starting | State::Stopping => {}
                }
                if !lease.held {
                    lease.held = true;
                    i.held += 1;
                }
            }
            // `rx` was subscribed before the state was read: a change since then wakes it.
            tokio::select! {
                r = rx.changed() => { if r.is_err() { return Err(Refusal::Unavailable("worker gone".into())); } }
                _ = tokio::time::sleep_until(deadline) => {
                    let what = match w.state() {
                        State::Stopping => "stopping",
                        State::Ready => "yielding its memory",
                        _ => "starting",
                    };
                    return Err(Refusal::Unavailable(format!("{} is still {what} after {} s (hold-timeout-s)", w.name, hold.as_secs())));
                }
                _ = gone.wait() => return Err(Refusal::Gone),
            }
        }
    }

    fn pick_port(base: u16, slot: u16, avoid: &[u16]) -> u16 {
        let free = |p: u16| !avoid.contains(&p) && std::net::TcpListener::bind(("127.0.0.1", p)).is_ok();
        let want = base.saturating_add(slot);
        if free(want) {
            return want;
        }
        (base..base.saturating_add(256)).find(|p| free(*p)).unwrap_or(0)
    }

    /// Bytes every other model's hot cache holds (its chunks).
    fn hot_cache_others(&self, name: &str) -> u64 {
        let cb = self.pool.get().map(|p| p.opts.chunk_bytes).unwrap_or(0);
        self.workers
            .read()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.as_str() != name)
            .map(|(_, w)| w.inner.lock().unwrap().adopt.len() as u64 * cb)
            .sum()
    }

    /// The host-RAM pool (docs/MANAGER.md §7.1), from [manager] and the workers' resolved
    /// mem-host-reserve-mib; filled and kept in the background.
    pub fn start_pool(self: &Arc<Self>, reserve_bytes: u64) {
        if let Ok(h) = tokio::runtime::Handle::try_current() {
            let _ = self.rt.set(h);
        }
        let _ = self.weak.set(Arc::downgrade(self));
        let cfg = self.cfg();
        let m = &cfg.manager;
        let _ = self.host_reserve.set(reserve_bytes);
        if !m.on("hot-cache") {
            return;
        }
        let mib = |k: &str| (m.int(k) as u64) << 20;
        let opts = PoolOpts {
            chunk_bytes: mib("hot-cache-pool-chunk-mib"),
            initial_bytes: mib("hot-cache-pool-initial-mib"),
            grow_watermark_bytes: mib("hot-cache-pool-grow-watermark-mib"),
            grow_step_bytes: mib("hot-cache-pool-grow-step-mib"),
            max_bytes: mib("hot-cache-pool-max-mib"),
            shrink_below_bytes: mib("hot-cache-pool-shrink-below-mib"),
            reserve_bytes,
            check: Duration::from_millis(m.int("hot-cache-pool-check-ms") as u64),
            grow_room_bytes: mib("hot-cache-pool-grow-room-mib"),
            regrow_hold: Duration::from_secs(m.int("hot-cache-pool-regrow-hold-s") as u64),
        };
        let logs = self.logs.clone();
        let me: Arc<str> = "manager".into();
        let pool = HostPool::new(
            opts,
            Box::new({
                let pending = self.host_pending.clone();
                move || {
                    let available = crate::pool::mem_available();
                    if available < 0 { return available; }
                    (available - *pending.lock().unwrap() as i64).max(0)
                }
            }),
            Box::new(move |s| logs.line(&me, s)),
        );
        let me: Arc<dyn Reclaim> = self.clone();
        pool.set_reclaim(Arc::downgrade(&me));
        pool.start();
        let _ = self.pool.set(pool);
    }

    /// Answers a worker's control socket (core/manager_protocol.h): `ASK <bytes>` gets
    /// `ALIVE <n> <chunk_bytes>` and n pool chunks, or n = 0 (the directories). Ends when the
    /// worker's end closes.
    fn serve_control(self: &Arc<Self>, w: Arc<Worker>, c: OwnedFd) {
        let m = self.clone();
        std::thread::spawn(move || {
            let mut line = Vec::new();
            let mut buf = [0u8; 256];
            // Descriptors a GIVE line carries (SCM_RIGHTS), in arrival order.
            let mut host_grants = BTreeMap::<String, u64>::new();
            let mut given: std::collections::VecDeque<OwnedFd> = Default::default();
            loop {
                let n = recv_with_fds(c.as_raw_fd(), &mut buf, &mut given);
                if n <= 0 {
                    *m.host_pending.lock().unwrap() -= host_grants.values().sum::<u64>();
                    return;
                }
                line.extend_from_slice(&buf[..n as usize]);
                while let Some(nl) = line.iter().position(|&b| b == b'\n') {
                    let l: Vec<u8> = line.drain(..=nl).collect();
                    let l = String::from_utf8_lossy(&l);
                    let f: Vec<&str> = l.split_whitespace().collect();
                    match f.as_slice() {
                        [HOST_CLAIM, id, count] => {
                            let bytes = count.parse::<i64>().unwrap_or(0);
                            let mut granted = false;
                            if bytes > 0 && !host_grants.contains_key(*id) {
                                if let Some(pool) = m.pool.get() {
                                    pool.make_room(bytes as u64, &w.name);
                                }
                                let mut pending = m.host_pending.lock().unwrap();
                                let reserve = m.host_reserve.get().copied().unwrap_or(4096 << 20);
                                let available = crate::pool::mem_available().max(0) as u64;
                                if available.saturating_sub(reserve).saturating_sub(*pending) >= bytes as u64 {
                                    *pending += bytes as u64;
                                    host_grants.insert(id.to_string(), bytes as u64);
                                    granted = true;
                                }
                            }
                            let answer = if granted { GRANT } else { REFUSE };
                            let reason = if !granted && bytes > 0 { " host_pressure" } else { "" };
                            send_fds(c.as_raw_fd(), format!("{answer} {id}{reason}\n").as_bytes(), &[]);
                        }
                        [HOST_DONE, id] => {
                            if let Some(bytes) = host_grants.remove(*id) {
                                *m.host_pending.lock().unwrap() -= bytes;
                            }
                        }
                        [ASK, id, purpose, bytes] => {
                            let bytes: u64 = bytes.parse().unwrap_or(0);
                            let (chunks, cb) = if *purpose == PURPOSE_LAYERS {
                                m.give_layer_chunks(&w, bytes)
                            } else if *purpose == PURPOSE_STORE {
                                m.give_store_chunk(&w, bytes)
                            } else if let Some(rest) = purpose.strip_prefix("vram/") {
                                m.give_vram(&w, rest, bytes)
                            } else {
                                m.give_chunks(&w, bytes)
                            };
                            let head = format!("{ALIVE} {id} {} {cb}\n", chunks.len());
                            let fds: Vec<RawFd> = chunks.iter().map(|f| f.as_raw_fd()).collect();
                            send_fds(c.as_raw_fd(), head.as_bytes(), &fds);
                        }
                        [RECLAIMED, id, bytes] => {
                            let id: u64 = id.parse().unwrap_or(0);
                            if let Some(tx) = w.inner.lock().unwrap().reclaims.remove(&id) {
                                let _ = tx.send(bytes.parse().unwrap_or(0));
                            }
                        }
                        [verb, id, bytes, ..] if *verb == CLAIM || *verb == CLAIM_REQUEST => {
                            // Phase 3c: the manager arbitrates; answered from its own thread.
                            let (m2, w2, id, bytes) = (m.clone(), w.clone(), id.to_string(), bytes.parse::<i64>().unwrap_or(0));
                            let why = f.get(3..).map(|x| x.join(" ")).unwrap_or_default();
                            let timeout = Duration::from_millis(
                                w.inner.lock().unwrap().resolved.as_ref().ok()
                                    .and_then(|r| r.get("--mem-claim-timeout").and_then(|v| v.parse::<u64>().ok()))
                                    .unwrap_or(120) * 1000,
                            );
                            let keep = c.try_clone().ok();
                            let lifetime = crate::arbiter::ClaimLifetime::capture(&w, *verb == CLAIM_REQUEST);
                            w.inner.lock().unwrap().claims_waiting += 1;
                            m.logs.line(&w.name, &format!("[manager] claim {id} queued: {:.2} GiB ({why})", bytes as f64 / (1u64 << 30) as f64));
                            std::thread::spawn(move || {
                                let o = m2.arbitrate(&w2, &id, bytes, &why, timeout, lifetime);
                                w2.inner.lock().unwrap().claims_waiting -= 1;
                                {
                                    let mut s = m2.arb_stats.lock().unwrap();
                                    if o.granted { s.0 += 1 } else { s.1 += 1 }
                                }
                                let line = crate::arbiter::claim_answer(&id, bytes, &o);
                                if let Some(k) = keep {
                                    send_fds(k.as_raw_fd(), line.as_bytes(), &[]);
                                }
                            });
                        }
                        [FILLED, key] => {
                            let k = m.vram_key(&w, key);
                            if let Some(l) = m.vram.lock().unwrap().as_mut() {
                                l.filled(&k);
                            }
                            m.logs.line(&w.name, &format!("[manager] VRAM blocks of {key}: filled"));
                        }
                        [UNMAPPED, key, list] => {
                            let k = m.vram_key(&w, key);
                            let n = m.vram.lock().unwrap().as_mut().map(|l| l.unmapped(&k, list)).unwrap_or(0);
                            if n > 0 {
                                m.logs.line(&w.name, &format!("[manager] VRAM blocks of {key}: {:.2} GiB released (the worker unmapped them)", n as f64 / GIB));
                            }
                        }
                        [GIVE, purpose, n] => {
                            // Chunks handed back (the worker unmapped them first), known by inode.
                            let n: usize = n.parse().unwrap_or(0);
                            let fds: Vec<OwnedFd> = (0..n).filter_map(|_| given.pop_front()).collect();
                            m.take_back(&w, purpose, &fds);
                        }
                        [DONE, id] => {
                            // DONE comes right after a runtime claim's grant, before its commit:
                            // the grant stays counted until the card shows it (arbiter::Grant).
                            if let Some(g) = m.grants.lock().unwrap().get_mut(*id) { g.done = true; }
                        }
                        [EVENT, kind, ..] => {
                            let body = l.splitn(3, ' ').nth(2).unwrap_or("").trim();
                            m.event(&w, kind, body);
                        }
                        _ => m.logs.line(&w.name, &format!("[manager] control: a line this manager does not read: {}", l.trim())),
                    }
                }
            }
        });
    }

    /// An event from a worker (core/mempress/mevents.h): its extents, as it pushes them.
    fn event(&self, w: &Worker, kind: &str, body: &str) {
        match kind {
            EVENT_EXTENTS => match serde_json::from_str::<crate::policy::EngineView>(body) {
                Ok(v) => w.inner.lock().unwrap().view = Some((v, Instant::now())),
                Err(e) => self.logs.line(&w.name, &format!("[manager] an extents event this manager cannot read: {e}")),
            },
            _ => {}
        }
    }

    /// The card's VRAM pressure as the manager measures it (docs/MANAGER.md §14: it owns the
    /// thresholds and the grants in flight), told to every worker on that card whenever the level
    /// changes and to a new worker at once: "PRESSURE vram <level>". An engine holds no threshold of
    /// its own; it only acts on the word (copy-on-idle, slack given back).
    pub fn push_pressure(&self) {
        let cfg = self.cfg();
        let m = &cfg.manager;
        let ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
        let mut levels: BTreeMap<String, &'static str> = BTreeMap::new();
        for w in ws {
            let (dev, fd, sent) = {
                let i = w.inner.lock().unwrap();
                let fd = match (&i.control, i.pid) {
                    (Some(c), Some(_)) => c.as_raw_fd(),
                    _ => continue,
                };
                let dev = i.resolved.as_ref().ok().and_then(|r| r.get("--mem-device")).unwrap_or("").to_string();
                (dev, fd, i.pressure_sent)
            };
            let level = *levels.entry(dev.clone()).or_insert_with(|| {
                let Some((total, free)) = crate::arbiter::vram(&dev) else { return "none" };
                let q = self.committing("", free);
                crate::policy::pressure_level(
                    total, free, m.int("mem-vram-reserve-mib") << 20, q, m.int("mem-vram-watermark-floor-mib") << 20,
                    m.float("mem-watermark-fraction"),
                    self.claims_arbitrating.load(std::sync::atomic::Ordering::SeqCst) > 0,
                    self.claims_short.load(std::sync::atomic::Ordering::SeqCst) > 0,
                )
            });
            if sent == Some(level) {
                continue;
            }
            let l = crate::arbiter::pressure_line(level);
            let n = unsafe { libc::send(fd, l.as_ptr() as *const libc::c_void, l.len(), libc::MSG_NOSIGNAL) };
            if n == l.len() as isize {
                w.inner.lock().unwrap().pressure_sent = Some(level);
                self.logs.line(&w.name, &format!("[manager] pressure: vram {level}"));
            }
        }
        *self.pressure.lock().unwrap() = levels.into_iter().map(|(k, v)| (k, v.to_string())).collect();
    }

    fn sample_host(&self, cgroup: &Path) -> Option<u64> {
        let read = |name: &str| std::fs::read_to_string(cgroup.join(name)).ok();
        let count = read("memory.events").and_then(|events| {
            events.lines().find_map(|line| line.strip_prefix("oom_kill ")?.parse::<u64>().ok())
        });
        let active: BTreeMap<_, _> = self.workers.read().unwrap().values().filter_map(|w| {
            let i = w.inner.lock().unwrap();
            i.pid.map(|pid| (w.name.to_string(), (pid, i.in_flight, i.held)))
        }).collect();
        let usage = self.pool.get().map(|p| p.stats());
        let record = serde_json::json!({
            "host_available_bytes": crate::pool::mem_available(),
            "cgroup_bytes": read("memory.current").and_then(|s| s.trim().parse::<u64>().ok()),
            "swap_bytes": read("memory.swap.current").and_then(|s| s.trim().parse::<u64>().ok()),
            "memory_pressure": read("memory.pressure").map(|s| s.trim().replace('\n', " ")),
            "oom_kill": count, "pool": usage, "host_grants_bytes": *self.host_pending.lock().unwrap(),
            "workers_pid_in_flight_held": active,
        });
        let now = Instant::now();
        let mut history = self.pressure_history.lock().unwrap();
        while history.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_secs(60))
            || history.len() >= 1024 {
            history.pop_front();
        }
        history.push_back((now, record.to_string()));
        count
    }

    fn dump_host_history(&self, reason: &str) {
        let history = self.pressure_history.lock().unwrap().clone();
        for (at, sample) in history {
            self.log(&format!("memory history {reason} -{}ms {sample}", at.elapsed().as_millis()));
        }
    }

    /// The pressure thread: every mem-pressure-poll-ms.
    pub fn start_pressure(self: &Arc<Self>) {
        let me = Arc::downgrade(self);
        let relative = std::fs::read_to_string("/proc/self/cgroup").ok().and_then(|s|
            s.lines().find_map(|l| l.strip_prefix("0::").map(|p| p.trim_start_matches('/').to_owned())));
        let cgroup = Path::new("/sys/fs/cgroup").join(relative.unwrap_or_default());
        let mut previous_oom = None;
        std::thread::spawn(move || loop {
            let Some(m) = me.upgrade() else { return };
            let ms = m.cfg().manager.int("mem-pressure-poll-ms") as u64;
            let current = m.sample_host(&cgroup);
            if previous_oom.zip(current).is_some_and(|(before, after)| after > before) {
                m.dump_host_history("oom_kill");
            }
            previous_oom = current;
            m.push_pressure();
            drop(m);
            std::thread::sleep(Duration::from_millis(ms));
        });
    }

    /// Chunks for `w`'s RAM copies of parked layers: as many as are free now (maybe none), the
    /// pool growing for the rest at its next tick (the worker asks again at its next park).
    fn give_layer_chunks(&self, w: &Worker, bytes: u64) -> (Vec<OwnedFd>, u64) {
        let Some(pool) = self.pool.get() else { return (Vec::new(), 0) };
        let cb = pool.opts.chunk_bytes;
        let list = pool.take_some(&format!("{}:layers", w.name), bytes);
        let (ids, fds): (Vec<u64>, Vec<OwnedFd>) = list.into_iter().unzip();
        self.logs.line(&w.name, &format!(
            "[manager] layer copies: {} chunks ({:.2} GiB) of {:.2} GiB asked",
            ids.len(), (ids.len() as u64 * cb) as f64 / GIB, bytes as f64 / GIB));
        w.inner.lock().unwrap().layers.extend(ids);
        (fds, cb)
    }

    /// "<worker>|<fingerprint>|": the worker's name, options and binary. A layout from other
    /// options or another build is under another prefix, and is never mapped again.
    /// The binary's modification time now (ns), part of a worker's ledger prefix.
    fn binary_mtime(&self) -> u128 {
        std::fs::metadata(&self.binary).and_then(|m| m.modified()).ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0)
    }

    /// `<worker>|<hash of an options fingerprint and a binary time>|`.
    fn vram_prefix_of(name: &str, fingerprint: &str, binary_mtime: u128) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        use std::hash::{Hash, Hasher};
        fingerprint.hash(&mut h);
        binary_mtime.hash(&mut h);
        format!("{name}|{:016x}|", h.finish())
    }

    /// The ledger prefix of `w`'s blocks. For a running worker it is the one captured at its start
    /// (the options it was started with and the binary it runs), whatever radiance.conf and
    /// build/bin/radiance have become since: its ASK, FILLED and UNMAPPED must keep addressing the
    /// blocks it maps (audit 2026-11-16 §3.2: a relink or a reload with the restart pending moved
    /// the key under it, so a park freed no VRAM and a restore's ask made a second set). For a
    /// stopped worker it is what its next start will have.
    pub(crate) fn vram_prefix(&self, w: &Worker) -> String {
        let fp = {
            let i = w.inner.lock().unwrap();
            if let Some(p) = &i.vram_prefix {
                return p.clone();
            }
            i.resolved.as_ref().map(|r| r.fingerprint.clone()).unwrap_or_default()
        };
        Self::vram_prefix_of(&w.name, &fp, self.binary_mtime())
    }

    /// The ledger's key: the worker's own layout key under its prefix.
    pub(crate) fn vram_key(&self, w: &Worker, key: &str) -> String {
        format!("{}{key}", self.vram_prefix(w))
    }

    /// Phase 3e: blocks of a worker's key ("<key>/<first block>/<n1,n2,...>": their sizes in the
    /// worker's map granules, which the ask carries); the low bit of the answer's size says the
    /// key already holds its contents. None (the worker commits its own) with vram-blocks off or
    /// HSA unusable.
    fn give_vram(&self, w: &Worker, rest: &str, granule: u64) -> (Vec<OwnedFd>, u64) {
        let cfg = self.cfg();
        if !cfg.manager.on("vram-blocks") {
            // Turned off since this worker's blocks were made: it commits its own, they go.
            if let Some(l) = self.vram.lock().unwrap().as_mut() {
                l.release_of(&w.name, "");
            }
            return (Vec::new(), 0);
        }
        let parts: Vec<&str> = rest.split('/').collect();
        let [key, first, sizes] = parts.as_slice() else { return (Vec::new(), 0) };
        let Ok(first) = first.parse::<usize>() else { return (Vec::new(), 0) };
        let Ok(sizes) = sizes.split(',').map(|n| n.parse::<u64>()).collect::<Result<Vec<u64>, _>>() else { return (Vec::new(), 0) };
        if sizes.len() > MAX_CHUNKS as usize || granule == 0 || granule & 1 != 0 {
            return (Vec::new(), 0);
        }
        let full = self.vram_key(w, key);
        let mut g = self.vram.lock().unwrap();
        if g.is_none() && self.vram_error.lock().unwrap().is_none() {
            // RADIANCE_MANAGER_FAKE_HSA (the e2e tests, no card): handles that are numbers.
            // Its value, when a directory, is a fake card whose "used" the blocks count in.
            let hsa = if let Some(v) = std::env::var_os("RADIANCE_MANAGER_FAKE_HSA") {
                let card = Some(PathBuf::from(v)).filter(|p| p.is_dir());
                Ok(crate::vram::Hsa::fake_on(2 << 20, Default::default(), card))
            } else {
                crate::vram::Hsa::start()
            };
            match hsa {
                Ok(hsa) => {
                    self.log(&format!("vram blocks: HSA ready, the card's granule {} KiB", hsa.granule >> 10));
                    *g = Some(crate::vram::Ledger { hsa, keys: Default::default() });
                }
                Err(e) => {
                    self.log(&format!("vram blocks: HSA unusable ({e}); workers commit their own"));
                    *self.vram_error.lock().unwrap() = Some(e);
                }
            }
        }
        let Some(l) = g.as_mut() else { return (Vec::new(), 0) };
        match l.give(&full, &w.name, first, &sizes, granule) {
            Ok((fds, filled)) => {
                if first == 0 {
                    self.logs.line(&w.name, &format!("[manager] VRAM blocks of {key}: {}", if filled { "handed back filled (its weights are on the card)" } else { "fresh" }));
                }
                (fds, granule | filled as u64)
            }
            Err(e) => {
                self.logs.line(&w.name, &format!("[manager] VRAM blocks of {key}: {e}"));
                (Vec::new(), 0)
            }
        }
    }

    /// Phase 3e: VRAM blocks no worker maps (a stopped model's weights), least recently used
    /// first, released for a claim of `claimer`. Its own blocks under its current options stay
    /// (its start maps them again); its blocks of other options or builds go first. Bytes released.
    pub(crate) fn release_idle_vram(&self, claimer: &Worker, need: u64) -> u64 {
        let keep = self.vram_prefix(claimer);
        self.vram.lock().unwrap().as_mut().map(|l| {
            let stale = l.release_stale(&claimer.name, &keep);
            stale + if stale >= need { 0 } else { l.release_idle(need - stale, &keep) }
        }).unwrap_or(0)
    }

    /// Phase 3e: the bytes of `w`'s own idle blocks, which its start maps again instead of
    /// committing: already on the card, so not part of what a startup claim needs.
    pub(crate) fn own_idle_vram(&self, w: &Worker) -> u64 {
        if !self.cfg().manager.on("vram-blocks") {
            return 0;
        }
        let keep = self.vram_prefix(w);
        self.vram.lock().unwrap().as_ref().map(|l| l.idle_under(&keep)).unwrap_or(0)
    }

    /// Phase 3e: a startup claim of `w` was granted net of its idle blocks: they are kept for it.
    pub(crate) fn reserve_own_vram(&self, w: &Worker) {
        let keep = self.vram_prefix(w);
        if let Some(l) = self.vram.lock().unwrap().as_mut() {
            l.reserve(&keep, &w.name);
        }
    }

    /// One pool chunk for a host-store segment of `bytes` (phase 3d), or none.
    fn give_store_chunk(&self, w: &Worker, bytes: u64) -> (Vec<OwnedFd>, u64) {
        let Some(pool) = self.pool.get() else { return (Vec::new(), 0) };
        let cb = pool.opts.chunk_bytes;
        if bytes > cb {
            return (Vec::new(), cb);
        }
        let list = pool.take_some(&format!("{}:store", w.name), bytes);
        let (ids, fds): (Vec<u64>, Vec<OwnedFd>) = list.into_iter().unzip();
        w.inner.lock().unwrap().store.extend(ids);
        (fds, cb)
    }

    /// Chunks a worker handed back with GIVE: released to the pool (their pages are faulted again).
    fn take_back(&self, w: &Worker, purpose: &str, fds: &[OwnedFd]) {
        let Some(pool) = self.pool.get() else { return };
        let mut ids = Vec::new();
        {
            let mut i = w.inner.lock().unwrap();
            let held = if purpose == PURPOSE_STORE { &mut i.store } else { &mut i.layers };
            for f in fds {
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                if unsafe { libc::fstat(f.as_raw_fd(), &mut st) } != 0 {
                    continue;
                }
                if let Some(id) = pool.id_of_inode(held, st.st_ino as u64) {
                    held.retain(|x| *x != id);
                    ids.push(id);
                }
            }
        }
        if ids.len() != fds.len() {
            self.logs.line(&w.name, &format!("[manager] GIVE {purpose}: {} of {} descriptors are not its chunks", fds.len() - ids.len(), fds.len()));
        }
        pool.release(&ids);
    }

    /// RECLAIM store to `w`: its idle host-store segments come back as GIVE lines before RECLAIMED.
    /// Bytes given back.
    fn reclaim_store(&self, w: &Worker, wait: Duration) -> u64 {
        let Some(pool) = self.pool.get() else { return 0 };
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 40);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (tx, rx) = std::sync::mpsc::channel();
        let before = {
            let mut i = w.inner.lock().unwrap();
            if i.store.is_empty() {
                return 0;
            }
            let fd = match (&i.control, i.pid) {
                (Some(c), Some(_)) => c.as_raw_fd(),
                _ => return 0,
            };
            i.reclaims.insert(id, tx);
            let l = format!("{RECLAIM} {id} {PURPOSE_STORE}\n");
            unsafe { libc::send(fd, l.as_ptr() as *const libc::c_void, l.len(), libc::MSG_NOSIGNAL) };
            i.store.len()
        };
        if rx.recv_timeout(wait).is_err() {
            w.inner.lock().unwrap().reclaims.remove(&id);
            return 0;
        }
        let after = w.inner.lock().unwrap().store.len();
        let bytes = before.saturating_sub(after) as u64 * pool.opts.chunk_bytes;
        if bytes > 0 {
            self.logs.line(&w.name, &format!("[manager] host-store segments given back: {:.2} GiB (host RAM short)", bytes as f64 / GIB));
        }
        bytes
    }

    /// RECLAIM layers to `w`; waits up to `wait` for RECLAIMED (the worker unpinned, unmapped and
    /// closed them), then drops the chunks. Bytes freed.
    fn reclaim_from(&self, w: &Worker, wait: Duration) -> u64 {
        let Some(pool) = self.pool.get() else { return 0 };
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let (tx, rx) = std::sync::mpsc::channel();
        let (ids, sent) = {
            let mut i = w.inner.lock().unwrap();
            if i.layers.is_empty() {
                return 0;
            }
            let fd = match (&i.control, i.pid) {
                (Some(c), Some(_)) => Some(c.as_raw_fd()),
                _ => None,
            };
            let sent = if let Some(fd) = fd {
                i.reclaims.insert(id, tx);
                let l = format!("{RECLAIM} {id} {PURPOSE_LAYERS}\n");
                unsafe { libc::send(fd, l.as_ptr() as *const libc::c_void, l.len(), libc::MSG_NOSIGNAL) };
                true
            } else {
                false
            };
            (i.layers.clone(), sent)
        };
        let wait = wait.max(Duration::from_millis(self.cfg().manager.int("mem-layer-reclaim-timeout-ms") as u64));
        if sent && !matches!(rx.recv_timeout(wait), Ok(bytes) if bytes > 0) {
            w.inner.lock().unwrap().reclaims.remove(&id);
            self.logs.line(&w.name, "[manager] layer copies: reclaim refused or timed out; chunks kept");
            return 0;
        }
        w.inner.lock().unwrap().layers.retain(|x| !ids.contains(x));
        pool.drop_held(&ids);
        let bytes = ids.len() as u64 * pool.opts.chunk_bytes;
        self.logs.line(&w.name, &format!("[manager] layer copies taken back: {:.2} GiB (host RAM short)", bytes as f64 / GIB));
        bytes
    }

    /// Chunks for a save of `bytes` by `w`, within hot-cache-cap-mib less the other models'
    /// caches; the pool grows for it within its max and the host's room (`take_growing`); none
    /// when it cannot (the worker saves to the directories).
    fn give_chunks(&self, w: &Worker, bytes: u64) -> (Vec<OwnedFd>, u64) {
        let Some(pool) = self.pool.get() else { return (Vec::new(), 0) };
        let cb = pool.opts.chunk_bytes;
        let cap = (self.cfg().manager.int("hot-cache-cap-mib") as u64) << 20;
        let room = cap.saturating_sub(self.hot_cache_others(&w.name));
        let need = bytes.div_ceil(cb) * cb;
        let got = if need <= room { pool.take_growing(&w.name, bytes) } else { None };
        match got {
            Some(list) => {
                let (ids, fds): (Vec<u64>, Vec<OwnedFd>) = list.into_iter().unzip();
                self.logs.line(&w.name, &format!("[manager] hot cache: {} chunks ({:.2} GiB) for a save of {:.2} GiB",
                                                 ids.len(), (ids.len() as u64 * cb) as f64 / GIB, bytes as f64 / GIB));
                w.inner.lock().unwrap().save.extend(ids);
                (fds, cb)
            }
            None => {
                self.logs.line(&w.name, &format!(
                    "[manager] hot cache: no room for a save of {:.2} GiB (pool {:.2} GiB free, cap room {:.2} GiB): the worker saves to its directories",
                    bytes as f64 / GIB,
                    { let s = pool.stats(); ((s.free_faulted + s.free_unfaulted) as u64 * cb) as f64 / GIB },
                    room as f64 / GIB));
                w.inner.lock().unwrap().saved_elsewhere = true;
                (Vec::new(), cb)
            }
        }
    }

    fn fail_start(&self, w: &Worker, gen: u64, why: String) {
        let mut i = w.inner.lock().unwrap();
        if i.gen != gen {
            return;
        }
        self.logs.line(&w.name, &format!("[manager] start failed: {why}"));
        i.failure = Some((why, Instant::now()));
        if let Some(pid) = i.pid {
            unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        } else {
            i.state = State::Stopped;
        }
        drop(i);
        w.bump();
    }

    /// Starts `w` (its state is already Starting) and waits until it is ready or failed.
    async fn start(self: Arc<Self>, w: Arc<Worker>) {
        let cfg = self.cfg();
        let (resolved, gen) = {
            let mut i = w.inner.lock().unwrap();
            i.gen += 1;
            i.starts += 1;
            i.failure = None;
            (i.resolved.clone(), i.gen)
        };
        let resolved = match resolved {
            Ok(r) => r,
            Err(e) => return self.fail_start(&w, gen, e),
        };
        let (bind_failures, avoid) = {
            let i = w.inner.lock().unwrap();
            (i.bind_failures, i.avoid_ports.clone())
        };
        if bind_failures == 1 {
            tokio::time::sleep(Duration::from_millis(300)).await;   // the same port again, after a moment
        }
        let port = Self::pick_port(cfg.manager.int("worker-port-base") as u16, w.slot, &avoid);
        if port == 0 {
            return self.fail_start(&w, gen, "no free loopback port".into());
        }
        let mut args = resolve::base_args(&cfg.path, &w.name, port);
        // The hot cache: the last save's chunks are inherited from descriptor FD_CHUNK0 on; the
        // chunks to save into are asked for on the control socket at the exit.
        let mut adopt_fds: Vec<OwnedFd> = Vec::new();
        if let (true, Some(pool)) = (cfg.manager.on("hot-cache"), self.pool.get()) {
            let ids = {
                let mut i = w.inner.lock().unwrap();
                i.saved_elsewhere = false;
                i.adopt.clone()
            };
            if let Some(f) = pool.dup(&ids) {
                adopt_fds = f;
            }
            args.extend([
                FLAG_HOT_CACHE.into(),
                "on".into(),
                FLAG_ADOPT_CHUNKS.into(),
                adopt_fds.len().to_string(),
                FLAG_CHUNK_MIB.into(),
                (pool.opts.chunk_bytes >> 20).to_string(),
            ]);
        }
        // What every worker is told, hot cache or not: it has a manager (descriptor FD_CONTROL is
        // the control socket: its claims and orders are the manager's), and the VRAM it leaves
        // unclaimed when it sizes itself is the manager's reserve.
        args.extend([
            FLAG_MANAGER_LINK.into(),
            FLAG_VRAM_RESERVE.into(),
            cfg.manager.get("mem-vram-reserve-mib").to_string(),
        ]);
        // The control socket (core/manager_protocol.h).
        let mut sv = [-1; 2];
        let control = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0, sv.as_mut_ptr()) };
        let (ours, theirs) = if control == 0 {
            unsafe { (Some(OwnedFd::from_raw_fd(sv[0])), Some(OwnedFd::from_raw_fd(sv[1]))) }
        } else {
            (None, None)
        };

        let mut cmd = Command::new(&self.binary);
        cmd.args(&args)
            .env("RADIANCE_HOME", &self.radiance_home)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // What the child inherits: (descriptor here, number there). Built before the fork: the
        // child may not allocate.
        let mut moves: Vec<(RawFd, RawFd)> = Vec::new();
        if let Some(t) = &theirs {
            moves.push((t.as_raw_fd(), FD_CONTROL));
        }
        for (k, f) in adopt_fds.iter().enumerate() {
            moves.push((f.as_raw_fd(), FD_CHUNK0 + k as i32));
        }
        let mut high: Vec<RawFd> = vec![-1; moves.len()];
        let parent = std::process::id() as i32;
        unsafe {
            cmd.pre_exec(move || {
                // Async-signal-safe only. Die with the manager; if it is already gone, now.
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0);
                if libc::getppid() != parent {
                    libc::_exit(1);
                }
                // A worker outlives a crashed manager long enough to save its KV to the
                // directories (PDEATHSIG's SIGTERM); its output pipe is then broken, and a log
                // line must not kill it with SIGPIPE first. Ignored stays ignored across exec.
                libc::signal(libc::SIGPIPE, libc::SIG_IGN);
                remap_worker_fds(&moves, &mut high)
            });
        }
        // What this process is: the options it is started with and the binary as it is now.
        let vram_prefix = Self::vram_prefix_of(&w.name, &resolved.fingerprint, self.binary_mtime());
        let (tx, rx) = oneshot::channel();
        let sent = self.spawner.lock().unwrap().send(SpawnReq { cmd, reply: tx });
        let child = match (sent, rx.await) {
            (Ok(()), Ok(Ok(c))) => c,
            (_, Ok(Err(e))) => return self.fail_start(&w, gen, format!("{}: {e}", self.binary.display())),
            _ => return self.fail_start(&w, gen, "the spawner is gone".into()),
        };
        drop(adopt_fds);
        drop(theirs);
        let pid = child.id();
        {
            let mut i = w.inner.lock().unwrap();
            i.pid = Some(pid);
            i.port = port;
            i.started = Some(Instant::now());
            i.ready_s = None;
            i.save.clear();
            i.control = ours;
            i.pressure_sent = None;
            i.running_fp = Some(resolved.fingerprint.clone());
            i.vram_prefix = Some(vram_prefix);
            i.pending_restart = false;
        }
        self.logs.line(&w.name, &format!("[manager] starting: pid {pid}, port {port}: {} {}", self.binary.display(), args.join(" ")));
        self.watch_child(w.clone(), gen, child);
        if let Some(c) = w.inner.lock().unwrap().control.as_ref().and_then(|c| c.try_clone().ok()) {
            self.serve_control(w.clone(), c);
        }
        // The handshake's pressure line: the worker knows the level before it serves.
        self.push_pressure();

        // Ready when /health answers 200; failed when it exits first or times out.
        let timeout = Duration::from_secs(cfg.manager.int("worker-start-timeout-s") as u64);
        let poll = Duration::from_millis(cfg.manager.int("worker-health-poll-ms") as u64);
        let t0 = Instant::now();
        loop {
            {
                let i = w.inner.lock().unwrap();
                if i.gen != gen || i.state != State::Starting || i.pid.is_none() {
                    return; // exited (watch_child recorded why) or being stopped
                }
            }
            if health(port).await {
                let mut i = w.inner.lock().unwrap();
                if i.gen != gen || i.state != State::Starting {
                    return;
                }
                i.state = State::Ready;
                i.bind_failures = 0;
                i.avoid_ports.clear();
                i.ready_s = Some(t0.elapsed().as_secs_f64());
                drop(i);
                self.logs.line(&w.name, &format!("[manager] ready in {:.1} s", t0.elapsed().as_secs_f64()));
                w.bump();
                let (m, name) = (self.clone(), w.name.to_string());
                tokio::spawn(async move { m.learn_meta(&name, port).await });
                return;
            }
            if t0.elapsed() > timeout {
                return self.fail_start(&w, gen, format!("no /health 200 within {} s (worker-start-timeout-s)", timeout.as_secs()));
            }
            tokio::time::sleep(poll).await;
        }
    }

    /// Output pipes into the logs, and a waiter for the exit.
    fn watch_child(self: &Arc<Self>, w: Arc<Worker>, gen: u64, mut child: Child) {
        let mut readers = Vec::new();
        for pipe in [child.stdout.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
                     child.stderr.take().map(|p| Box::new(p) as Box<dyn std::io::Read + Send>)]
            .into_iter()
            .flatten()
        {
            let (logs, name) = (self.logs.clone(), w.name.clone());
            let (done_tx, done_rx) = mpsc::channel::<()>();
            readers.push(done_rx);
            std::thread::spawn(move || {
                let _done = done_tx;
                let mut r = BufReader::new(pipe);
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    match r.read_until(b'\n', &mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => logs.line(&name, &String::from_utf8_lossy(&buf)),
                    }
                }
            });
        }
        let m = self.clone();
        let rt = tokio::runtime::Handle::current();
        std::thread::spawn(move || {
            let status = child.wait();
            // Let the pipes drain, so a failed start's last words are in the log before the exit
            // is reported (bounded: a grandchild may hold a pipe open).
            let until = Instant::now() + Duration::from_millis(500);
            for r in readers {
                let _ = r.recv_timeout(until.saturating_duration_since(Instant::now()));
            }
            rt.spawn(async move { m.exited(w, gen, status.ok()).await });
        });
    }

    async fn exited(self: Arc<Self>, w: Arc<Worker>, gen: u64, status: Option<ExitStatus>) {
        if status.is_some_and(|s| !s.success()) {
            self.dump_host_history(&format!("{} exited", w.name));
        }
        // Phase 3e: its mappings went with it; its VRAM blocks stay for its next start.
        if let Some(l) = self.vram.lock().unwrap().as_mut() {
            l.exited(&w.name);
        }
        let (was, save, after) = {
            let mut i = w.inner.lock().unwrap();
            if i.gen != gen {
                return;
            }
            let was = i.state;
            let after = i.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            i.pid = None;
            i.state = State::Stopped;
            i.stop_deadline = None;
            i.stop_killed = false;
            i.running_fp = None;
            i.vram_prefix = None;
            i.control = None;
            i.last_exit = Some(ExitInfo {
                code: status.and_then(|s| s.code()),
                signal: status.and_then(|s| s.signal()),
                unix_s: now_unix(),
                after_s: after,
            });
            if was == State::Starting && i.failure.is_none() {
                // The last error line among the final ones, else the last line.
                let lines = self.logs.tail(Some(&w.name), 20);
                let tail = lines
                    .iter()
                    .rev()
                    .find(|l| l.text.starts_with("E ") || l.text.contains("error"))
                    .or(lines.last())
                    .map(|l| l.text.clone())
                    .unwrap_or_default();
                // The worker says its port was taken with its exit status (the contract's
                // EXIT_CANNOT_BIND), not with a log line to look for.
                let bind = status.and_then(|s| s.code()) == Some(EXIT_CANNOT_BIND);
                if bind && i.bind_failures < 3 {
                    // Its port was taken between the manager's probe and its bind: not a failed
                    // start yet. The requests it holds start it again (the same port once, after a
                    // moment, then another), and none is refused.
                    i.bind_failures += 1;
                    if i.bind_failures >= 2 {
                        let p = i.port;
                        i.avoid_ports.push(p);
                    }
                    self.logs.line(&w.name, &format!("[manager] the worker could not bind port {}: starting again ({} of 3)", i.port, i.bind_failures));
                } else if bind {
                    i.failure = Some((format!("could not bind its port {} in {} starts: {tail}", i.port, i.bind_failures + 1), Instant::now()));
                } else {
                    i.failure = Some((format!("exited during startup ({}): {tail}", describe(status)), Instant::now()));
                }
            }
            if let Some(pool) = self.pool.get() {
                // The worker is gone, and its pins with it: its layer chunks go back to the pool.
                pool.release(&std::mem::take(&mut i.layers));
                pool.release(&std::mem::take(&mut i.store));
            }
            i.reclaims.clear();
            i.yielding = None;
            (was, std::mem::take(&mut i.save), after)
        };
        // Grants of a worker that is gone are not memory anyone is about to commit.
        self.grants.lock().unwrap().retain(|_, g| g.worker != *w.name);
        // The hot cache: a complete save becomes the next start's adoption (the chunks it fills;
        // the rest and the previous save's go back to the pool); anything else keeps the previous.
        let mut note = String::new();
        if let (false, Some(pool)) = (save.is_empty(), self.pool.get()) {
            let cb = pool.opts.chunk_bytes;
            let p = pool
                .dup(&save)
                .map(|fds| {
                    let raw: Vec<RawFd> = fds.iter().map(|f| f.as_raw_fd()).collect();
                    kvsave::peek_chunks(kvsave::Chunks { fds: &raw, chunk: cb })
                })
                .unwrap_or_default();
            if p.complete && p.served == *w.name {
                let used = (p.file_bytes.div_ceil(cb) as usize).clamp(1, save.len());
                note = format!(
                    "; hot cache: {} entries, {} snapshots, {:.2} GiB in {} chunks handed to the next start",
                    p.entries, p.snapshots, p.file_bytes as f64 / GIB, used
                );
                let mut i = w.inner.lock().unwrap();
                let old = std::mem::replace(&mut i.adopt, save[..used].to_vec());
                i.last_save = Some(p);
                drop(i);
                pool.release(&save[used..]);
                pool.release(&old);
            } else {
                // An interrupted save is never adopted: nothing of it is kept.
                note = format!("; its exit save was not completed: abandoned, {} chunks back to the pool", save.len());
                pool.release(&save);
            }
        }
        // No new save: the previous one stays for the next start. If this worker loaded from it,
        // those records are holes now; say so (the engine leaves them out when it adopts).
        if !note.contains("handed to the next start") {
            if let Some(pool) = self.pool.get() {
                let adopt = w.inner.lock().unwrap().adopt.clone();
                if let Some(fds) = pool.dup(&adopt).filter(|f| !f.is_empty()) {
                    let raw: Vec<RawFd> = fds.iter().map(|f| f.as_raw_fd()).collect();
                    let p = kvsave::peek_chunks(kvsave::Chunks { fds: &raw, chunk: pool.opts.chunk_bytes });
                    if p.complete && p.consumed_bytes > 0 {
                        note.push_str(&format!(
                            "; the previous hot cache stays, but {:.1} of its {:.1} MiB of records were already loaded by the worker that ended and are gone with it",
                            p.consumed_bytes as f64 / (1 << 20) as f64,
                            p.data_bytes as f64 / (1 << 20) as f64
                        ));
                    }
                }
            }
        }
        // A save that went to the directories is newer than the hot cache's (which the worker
        // adopted and partly gave back): the next start adopts the directory's, and the old one is
        // neither handed over nor persisted.
        if let Some(pool) = self.pool.get() {
            let mut i = w.inner.lock().unwrap();
            if std::mem::take(&mut i.saved_elsewhere) && !note.contains("handed to the next start") && !i.adopt.is_empty() {
                let old = std::mem::take(&mut i.adopt);
                i.last_save = None;
                drop(i);
                pool.release(&old);
                note.push_str("; its save went to the directories, so the older hot-cache save is dropped");
            }
        }
        self.logs.line(
            &w.name,
            &format!("[manager] exited ({}) after {:.1} s, was {:?}{note}", describe(status), after, was),
        );
        w.bump();
        let retire = w.inner.lock().unwrap().retire;
        if retire {
            self.workers.write().unwrap().retain(|_, x| !Arc::ptr_eq(x, &w));
        }
    }

    /// SIGTERM (the worker saves its KV), SIGKILL after worker-stop-timeout-s; returns once it is
    /// gone. A worker that is not running returns at once.
    ///
    /// A worker is signalled once. A stop of a worker that is already stopping (a reload's restart
    /// and POST /manager/stop, an unload, rung H4, the manager's own stop) sends nothing: a second
    /// SIGTERM used to kill an engine in the middle of its exit save (audit 2026-11-16 §3.1). It
    /// waits for the same exit, under the deadline the first stop set; SIGKILL goes out once, at
    /// that deadline, from whichever stop is still waiting.
    pub async fn stop(self: &Arc<Self>, w: &Arc<Worker>, why: &str) {
        let timeout = Duration::from_secs(self.cfg().manager.int("worker-stop-timeout-s") as u64);
        let mut rx = w.changed.subscribe();
        let (pid, gen, first, deadline) = {
            let mut i = w.inner.lock().unwrap();
            match (i.state, i.pid) {
                (State::Stopped, _) => return,
                (_, None) => (None, i.gen, false, tokio::time::Instant::now() + timeout),
                (_, Some(p)) => {
                    let first = i.state != State::Stopping || i.stop_deadline.is_none();
                    if first {
                        i.state = State::Stopping;
                        i.stop_deadline = Some(tokio::time::Instant::now() + timeout);
                        i.stop_killed = false;
                    }
                    (Some(p), i.gen, first, i.stop_deadline.unwrap())
                }
            }
        };
        w.bump();
        if let Some(pid) = pid {
            if first {
                self.logs.line(&w.name, &format!("[manager] stopping ({why}): SIGTERM to {pid}"));
                unsafe { libc::kill(pid as i32, libc::SIGTERM) };
            } else {
                let left = deadline.saturating_duration_since(tokio::time::Instant::now());
                self.logs.line(
                    &w.name,
                    &format!("[manager] stopping ({why}): {pid} is already stopping, not signalled again; waiting for its exit ({:.0} s to its deadline)", left.as_secs_f64()),
                );
            }
        }
        loop {
            if w.state() == State::Stopped {
                return;
            }
            tokio::select! {
                _ = rx.changed() => {}
                _ = tokio::time::sleep_until(deadline) => {
                    {
                        let mut i = w.inner.lock().unwrap();
                        if i.gen == gen && !i.stop_killed {
                            if let Some(p) = i.pid {
                                i.stop_killed = true;
                                self.logs.line(&w.name, &format!("[manager] still running after {} s: SIGKILL (a save it was writing is abandoned)", timeout.as_secs()));
                                unsafe { libc::kill(p as i32, libc::SIGKILL) };
                            }
                        }
                    }
                    let _ = tokio::time::timeout(Duration::from_secs(10), async { while w.state() != State::Stopped { let _ = rx.changed().await; } }).await;
                    return;
                }
            }
        }
    }

    /// Starts `w` if stopped (POST /manager/start, preload) and waits for the outcome.
    pub async fn start_now(self: &Arc<Self>, w: &Arc<Worker>) -> Result<(), String> {
        let mut rx = w.changed.subscribe();
        {
            let mut i = w.inner.lock().unwrap();
            if i.state == State::Stopped {
                if let Err(e) = &i.resolved {
                    return Err(e.clone());
                }
                if let Some(p) = self.protocol_error.read().unwrap().clone() {
                    return Err(p);
                }
                i.state = State::Starting;
                drop(i);
                w.bump();
                let (m, ww) = (self.clone(), w.clone());
                tokio::spawn(async move { m.start(ww).await });
            }
        }
        loop {
            {
                let i = w.inner.lock().unwrap();
                match i.state {
                    State::Ready => return Ok(()),
                    State::Stopped => {
                        return Err(i.failure.as_ref().map(|f| f.0.clone()).unwrap_or_else(|| "stopped".into()))
                    }
                    _ => {}
                }
            }
            if rx.changed().await.is_err() {
                return Err("worker gone".into());
            }
        }
    }

    /// A pending restart (changed options) or retirement, once the worker is idle.
    pub async fn apply_pending(self: Arc<Self>, w: Arc<Worker>) {
        let (restart, retire) = {
            let i = w.inner.lock().unwrap();
            if i.in_flight > 0 || i.state != State::Ready {
                return;
            }
            (i.pending_restart, i.retire)
        };
        if retire {
            self.stop(&w, "removed from the configuration").await;
        } else if restart {
            self.restart(&w, "its options changed").await;
        }
    }

    /// Stop (saving its KV into the hot cache) and start again, if it was running.
    pub async fn restart(self: &Arc<Self>, w: &Arc<Worker>, why: &str) {
        let was = w.state();
        if matches!(was, State::Stopped) {
            w.inner.lock().unwrap().pending_restart = false;
            return;
        }
        w.inner.lock().unwrap().pending_restart = false;
        self.stop(w, why).await;
        if let Err(e) = self.start_now(w).await {
            self.logs.line(&w.name, &format!("[manager] restart: start failed: {e}"));
        }
    }

    /// Rolling restart (a new build): each running worker in turn, when idle.
    pub async fn rolling_restart(self: Arc<Self>, only: Option<String>) {
        use std::sync::atomic::Ordering;
        if self.rolling.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Err(e) = tokio::task::spawn_blocking({
            let b = self.binary.clone();
            move || resolve::check_protocol(&b)
        })
        .await
        .unwrap()
        {
            self.log(&format!("rolling restart refused: {e}"));
            *self.protocol_error.write().unwrap() = Some(e);
            self.rolling.store(false, Ordering::SeqCst);
            return;
        }
        let ws: Vec<Arc<Worker>> = self
            .workers
            .read()
            .unwrap()
            .values()
            .filter(|w| only.as_deref().is_none_or(|o| *w.name == *o))
            .cloned()
            .collect();
        for w in ws {
            if w.state() != State::Ready {
                continue;
            }
            let t0 = Instant::now();
            while w.inner.lock().unwrap().in_flight > 0 && t0.elapsed() < Duration::from_secs(3600) {
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
            self.restart(&w, "rolling restart").await;
        }
        self.log("rolling restart done");
        self.rolling.store(false, Ordering::SeqCst);
    }

    /// The manager's own stop: every worker saves and exits, then the hot caches are written to
    /// the save directory (persist-on-shutdown) for the next manager's workers.
    pub async fn shutdown(self: &Arc<Self>) {
        self.shutting_down.store(true, std::sync::atomic::Ordering::SeqCst);
        let ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
        let stops: Vec<_> = ws
            .iter()
            .map(|w| {
                let (m, w) = (self.clone(), w.clone());
                tokio::spawn(async move { m.stop(&w, "the manager is stopping").await })
            })
            .collect();
        for s in stops {
            let _ = s.await;
        }
        if !self.cfg().manager.on("persist-on-shutdown") {
            return;
        }
        let Some(pool) = self.pool.get() else { return };
        let cb = pool.opts.chunk_bytes;
        for w in ws {
            let (ids, dir) = {
                let i = w.inner.lock().unwrap();
                (i.adopt.clone(), i.resolved.as_ref().ok().and_then(|r| r.kv_save_dir()))
            };
            let (Some(fds), Some(dir)) = (pool.dup(&ids), dir) else { continue };
            if fds.is_empty() {
                continue;
            }
            let raw: Vec<RawFd> = fds.iter().map(|f| f.as_raw_fd()).collect();
            let c = kvsave::Chunks { fds: &raw, chunk: cb };
            if !kvsave::peek_chunks(c).complete {
                continue;
            }
            match kvsave::persist(c, &dir, &w.name, true) {
                Ok(p) => self.logs.line(&w.name, &format!("[manager] hot cache written to {}", p.display())),
                Err(e) => self.logs.line(&w.name, &format!("[manager] hot cache not written: {e}")),
            }
        }
        pool.stop();
    }

    /// GET /manager/status.
    pub fn status(&self) -> serde_json::Value {
        use serde_json::json;
        let cfg = self.cfg();
        let mut ws = Vec::new();
        let mut hot = 0u64;
        for (k, w) in self.workers.read().unwrap().iter() {
            let i = w.inner.lock().unwrap();
            let adopt = self.pool.get().filter(|_| !i.adopt.is_empty()).and_then(|pool| {
                let fds = pool.dup(&i.adopt)?;
                let raw: Vec<RawFd> = fds.iter().map(|f| f.as_raw_fd()).collect();
                Some(kvsave::peek_chunks(kvsave::Chunks { fds: &raw, chunk: pool.opts.chunk_bytes }))
            });
            hot += adopt.as_ref().map(|p| p.resident_bytes).unwrap_or(0);
            let chunks = i.adopt.len();
            let layer_chunks = i.layers.len();
            ws.push(json!({
                "model": k,
                "use": i.use_,
                "state": i.state,
                "pid": i.pid,
                "port": if i.pid.is_some() { Some(i.port) } else { None },
                "uptime_s": i.started.filter(|_| i.pid.is_some()).map(|t| t.elapsed().as_secs_f64()),
                "ready_after_s": i.ready_s,
                "in_flight": i.in_flight,
                "yielding": i.yielding,
                "held": i.held,
                // The extents it last pushed (phase 3b/3c), resident VRAM by class.
                "view": i.view.as_ref().map(|(g, at)| {
                    let mut by = serde_json::Map::new();
                    for e in g.extents.iter().filter(|e| e.state == crate::policy::STATE_RESIDENT) {
                        let k = format!("cls{}", e.cls);
                        let v = by.get(&k).and_then(|v| v.as_i64()).unwrap_or(0) + e.vram_bytes;
                        by.insert(k, json!(v));
                    }
                    json!({"age_ms": at.elapsed().as_millis() as u64, "engine_epoch": g.engine_epoch, "extents": g.extents.len(),
                           "in_flight": g.in_flight, "resident_by_class": by})
                }),
                "limit": self.limit(w, &i),
                "starts": i.starts,
                "last_exit": i.last_exit,
                "last_start_failure": i.failure.as_ref().map(|f| json!({"why": f.0, "ago_s": f.1.elapsed().as_secs()})),
                "restart_pending": i.pending_restart,
                "retiring": i.retire,
                "config_error": i.resolved.as_ref().err(),
                "layer_copy_chunks": layer_chunks,
                "store_chunks": i.store.len(),
                "hot_cache": adopt.map(|p| json!({
                    "chunks": chunks,
                    // Complete: the save its header describes, with no record a worker already
                    // loaded (and punched out) and never saved again.
                    "complete": p.complete && p.consumed_bytes == 0, "consumed_bytes": p.consumed_bytes,
                    "entries": p.entries, "snapshots": p.snapshots,
                    "file_bytes": p.file_bytes, "resident_bytes": p.resident_bytes,
                    "age_s": if p.complete { now_unix().saturating_sub(p.created_unix_ns / 1_000_000_000) as i64 } else { -1 },
                })),
            }));
        }
        let vram = match self.vram.lock().unwrap().as_ref() {
            Some(l) => {
                let (held, idle) = l.bytes();
                json!({"granule": l.hsa.granule, "held_bytes": held, "idle_bytes": idle, "keys": l.keys.len()})
            }
            None => json!({"error": *self.vram_error.lock().unwrap()}),
        };
        let arbiter = {
            let s = self.arb_stats.lock().unwrap();
            json!({"granted": s.0, "refused": s.1, "committing": self.grants.lock().unwrap().len(),
                   "arbitrating": self.claims_arbitrating.load(std::sync::atomic::Ordering::SeqCst)})
        };
        json!({
            "manager": {
                "pid": std::process::id(),
                "protocol": PROTOCOL_VERSION,
                "worker_binary": self.binary,
                "protocol_error": *self.protocol_error.read().unwrap(),
                "config": cfg.path,
                "listen": cfg.manager.get("listen"),
                "hot_cache_bytes": hot,
                "pool": self.pool.get().map(|p| p.stats()),
                "arbiter": arbiter,
                "pressure": *self.pressure.lock().unwrap(),
                "vram_blocks": vram,
                "hot_cache_cap_bytes": (cfg.manager.int("hot-cache-cap-mib") as u64) << 20,
                "rolling_restart": self.rolling.load(std::sync::atomic::Ordering::SeqCst),
                "started_unix": self.started_unix,
            },
            "workers": ws,
        })
    }
}

fn describe(s: Option<ExitStatus>) -> String {
    match s {
        Some(s) => match (s.code(), s.signal()) {
            (Some(c), _) => format!("code {c}"),
            (_, Some(g)) => format!("signal {g}"),
            _ => "unknown".into(),
        },
        None => "unknown".into(),
    }
}

/// GET /health on a worker: 200 within two seconds.
/// GET `path` on a worker, as JSON; None on any failure within 2 s.
pub async fn get_json(port: u16, path: &str) -> Option<serde_json::Value> {
    use http_body_util::{BodyExt, Empty};
    use hyper::body::Bytes;
    let fut = async {
        let s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.ok()?;
        let (mut tx, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(s)).await.ok()?;
        tokio::spawn(conn);
        let req = hyper::Request::get(path).header("host", format!("127.0.0.1:{port}")).body(Empty::<Bytes>::new()).ok()?;
        let r = tx.send_request(req).await.ok()?;
        if r.status() != 200 {
            return None;
        }
        let b = r.into_body().collect().await.ok()?.to_bytes();
        serde_json::from_slice(&b).ok()
    };
    tokio::time::timeout(Duration::from_secs(2), fut).await.ok().flatten()
}

pub async fn health(port: u16) -> bool {
    use http_body_util::Empty;
    use hyper::body::Bytes;
    let fut = async {
        let s = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.ok()?;
        let (mut tx, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(s)).await.ok()?;
        tokio::spawn(conn);
        let req = hyper::Request::get(ROUTE_HEALTH)
            .header("host", format!("127.0.0.1:{port}"))
            .body(Empty::<Bytes>::new())
            .ok()?;
        let r = tx.send_request(req).await.ok()?;
        Some(r.status() == 200)
    };
    matches!(tokio::time::timeout(Duration::from_secs(2), fut).await, Ok(Some(true)))
}

#[cfg(test)]
mod fd_remap_tests {
    use super::*;

    // Limits are changed only in the forked child; parallel tests and the manager retain theirs.
    fn spawn_with_fds(chunks: usize, limit: libc::rlim_t, cycle: bool, invalid: bool) -> std::io::Result<ExitStatus> {
        let originals: Vec<_> = (0..chunks + 1).map(|_| kvsave::memfd("fd-remap-test").unwrap()).collect();
        let sources: Vec<_> = originals.iter().map(|f| f.try_clone().unwrap()).collect();
        let mut moves: Vec<_> = sources.iter().enumerate().map(|(k, fd)| {
            let target = if cycle { sources[(k + 1) % sources.len()].as_raw_fd() }
                         else if k == 0 { FD_CONTROL } else { FD_CHUNK0 + k as i32 - 1 };
            (fd.as_raw_fd(), target)
        }).collect();
        let expected: Vec<_> = sources.iter().map(|fd| {
            let mut stat: libc::stat = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { libc::fstat(fd.as_raw_fd(), &mut stat) }, 0);
            stat.st_ino
        }).collect();
        if invalid { moves[0].0 = -1; }
        let mut scratch = vec![-1; moves.len()];
        let mut cmd = Command::new("/bin/true");
        unsafe {
            cmd.pre_exec(move || {
                let mut limits: libc::rlimit = std::mem::zeroed();
                if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limits) != 0 { return Err(std::io::Error::last_os_error()); }
                limits.rlim_cur = limit.min(limits.rlim_max);
                if libc::setrlimit(libc::RLIMIT_NOFILE, &limits) != 0 { return Err(std::io::Error::last_os_error()); }
                remap_worker_fds(&moves, &mut scratch)?;
                for (k, (_, dst)) in moves.iter().enumerate() {
                    let mut stat: libc::stat = std::mem::zeroed();
                    if libc::fstat(*dst, &mut stat) != 0 || stat.st_ino != expected[k] ||
                        libc::fcntl(*dst, libc::F_GETFD) & libc::FD_CLOEXEC != 0 {
                        return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
                    }
                }
                for fd in &scratch {
                    if libc::fcntl(*fd, libc::F_GETFD) != -1 {
                        return Err(std::io::Error::from_raw_os_error(libc::EINVAL));
                    }
                }
                Ok(())
            });
        }
        let result = cmd.status();
        // The parent still owns every original and duplicate, including the cyclic mapping case.
        for fd in sources.iter().chain(originals.iter()) {
            assert!(unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) } >= 0);
        }
        result
    }

    #[test]
    fn inherited_fds_restore_35_chunks_under_default_1024_limit() {
        assert!(spawn_with_fds(35, 1024, false, false).unwrap().success());
    }
    #[test]
    fn inherited_fds_restore_control_only_under_a_64_limit() {
        // Other parallel tests may own descriptors above 64. Start a fresh test process so
        // inherited test-harness traffic cannot exhaust this deliberately tiny child limit.
        const CHILD: &str = "RADIANCE_TEST_FD_LIMIT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            assert!(Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "manager::fd_remap_tests::inherited_fds_restore_control_only_under_a_64_limit"])
                .env(CHILD, "1").status().unwrap().success());
            return;
        }
        assert!(spawn_with_fds(0, 64, false, false).unwrap().success());
    }
    #[test]
    fn inherited_fds_preserve_source_target_cycles_and_close_scratch() {
        assert!(spawn_with_fds(3, 1024, true, false).unwrap().success());
    }
    #[test]
    fn inherited_fds_report_invalid_source_without_touching_parent() {
        assert_eq!(spawn_with_fds(0, 1024, false, true).unwrap_err().raw_os_error(), Some(libc::EBADF));
    }
}
