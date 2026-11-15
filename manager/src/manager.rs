//! Workers and their life cycle (docs/MANAGER.md §2, §5-§9): starting on demand, holding requests
//! while a worker starts, stopping, the hot-cache handoff at exit, reload and rolling restart.

use crate::config::{self, Config};
use crate::kvsave::{self, Peek};
use crate::logs::Logs;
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
    pub starts: u64,
    pub gen: u64,
    pub last_exit: Option<ExitInfo>,
    pub failure: Option<(String, Instant)>,
    pub resolved: Result<Resolved, String>,
    pub running_fp: Option<String>,
    pub pending_restart: bool,
    pub retire: bool,
    /// The model's hot cache: its last complete save (possibly empty), and the file the running
    /// worker saves into.
    pub adopt: Option<OwnedFd>,
    pub save: Option<OwnedFd>,
    /// The manager's end of the running worker's control socket.
    pub control: Option<OwnedFd>,
    pub last_save: Option<Peek>,
    pub use_: String,
}

pub struct Worker {
    pub name: Arc<str>,
    pub slot: u16,
    pub inner: Mutex<Inner>,
    pub changed: watch::Sender<u64>,
}

impl Worker {
    fn bump(&self) {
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
}

impl Drop for Lease {
    fn drop(&mut self) {
        let idle_restart = {
            let mut i = self.w.inner.lock().unwrap();
            i.in_flight -= 1;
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
    pub rolling: std::sync::atomic::AtomicBool,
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
        let m = Arc::new(Manager {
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
            rolling: false.into(),
        });
        m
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
            let adopt = kvsave::memfd(&format!("radiance-hot-cache:{}", m.name)).ok();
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
                    held: 0,
                    starts: 0,
                    gen: 0,
                    last_exit: None,
                    failure: None,
                    resolved: r,
                    running_fp: None,
                    pending_restart: false,
                    retire: false,
                    adopt,
                    save: None,
                    control: None,
                    last_save: None,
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
            "reloaded: {n} models; restart when idle: {}{}",
            if changed.is_empty() { "none".to_string() } else { changed.join(", ") },
            proto.map(|p| format!("; {p}")).unwrap_or_default()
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
            Lease { mgr: self.clone(), w: w.clone(), held: false, port: 0 }
        };
        let deadline = tokio::time::Instant::now() + hold;
        loop {
            let mut rx = w.changed.subscribe();
            {
                let mut i = w.inner.lock().unwrap();
                match i.state {
                    State::Ready => {
                        if lease.held {
                            i.held -= 1;
                            lease.held = false;
                        }
                        lease.port = i.port;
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
                    return Err(Refusal::Unavailable(format!("{} is still {} after {} s (hold-timeout-s)",
                        w.name, match w.state() { State::Stopping => "stopping", _ => "starting" }, hold.as_secs())));
                }
                _ = gone.wait() => return Err(Refusal::Gone),
            }
        }
    }

    fn pick_port(base: u16, slot: u16) -> u16 {
        let free = |p: u16| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok();
        let want = base.saturating_add(slot);
        if free(want) {
            return want;
        }
        (base..base.saturating_add(256)).find(|p| free(*p)).unwrap_or(0)
    }

    /// Bytes every other model's hot cache holds.
    fn hot_cache_others(&self, name: &str) -> u64 {
        self.workers
            .read()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.as_str() != name)
            .map(|(_, w)| {
                let i = w.inner.lock().unwrap();
                i.adopt.as_ref().map(|f| kvsave::peek(f.as_raw_fd()).resident_bytes).unwrap_or(0)
            })
            .sum()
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
        let port = Self::pick_port(cfg.manager.int("worker-port-base") as u16, w.slot);
        if port == 0 {
            return self.fail_start(&w, gen, "no free loopback port".into());
        }
        let mut args = resolve::base_args(&cfg.path, &w.name, port);
        // The hot cache: the last save to adopt, and a fresh file to save into, capped at what
        // the other models leave of hot-cache-cap-mib.
        let mut adopt_fd: Option<OwnedFd> = None;
        let mut save_fd: Option<OwnedFd> = None;
        if cfg.manager.on("hot-cache") {
            let cap = (cfg.manager.int("hot-cache-cap-mib") as u64) << 20;
            let room_mib = cap.saturating_sub(self.hot_cache_others(&w.name)) >> 20;
            adopt_fd = w.inner.lock().unwrap().adopt.as_ref().and_then(|f| f.try_clone().ok());
            if adopt_fd.is_some() {
                args.extend([FLAG_ADOPT_FD.into(), FD_ADOPT.to_string()]);
            }
            if room_mib > 0 {
                save_fd = kvsave::memfd(&format!("radiance-hot-cache:{}", w.name)).ok();
                if save_fd.is_some() {
                    args.extend([
                        FLAG_SAVE_FD.into(),
                        FD_SAVE.to_string(),
                        FLAG_SAVE_FD_CAP_MIB.into(),
                        room_mib.to_string(),
                    ]);
                }
            }
        }
        // Phase 3's control socket (docs/MANAGER.md §12): reserved, unused by protocol 1.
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
        let fds: [RawFd; 3] = [
            adopt_fd.as_ref().map(|f| f.as_raw_fd()).unwrap_or(-1),
            save_fd.as_ref().map(|f| f.as_raw_fd()).unwrap_or(-1),
            theirs.as_ref().map(|f| f.as_raw_fd()).unwrap_or(-1),
        ];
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
                // The descriptors to 3, 4, 5: first out of the way (they may be 3..5 already),
                // then into place; dup2 leaves the new ones inheritable.
                let mut high = [-1; 3];
                for k in 0..3 {
                    if fds[k] >= 0 {
                        high[k] = libc::fcntl(fds[k], libc::F_DUPFD_CLOEXEC, 100);
                        if high[k] < 0 {
                            return Err(std::io::Error::last_os_error());
                        }
                    }
                }
                for (k, want) in [FD_ADOPT, FD_SAVE, FD_CONTROL].into_iter().enumerate() {
                    if high[k] >= 0 && libc::dup2(high[k], want) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        let (tx, rx) = oneshot::channel();
        let sent = self.spawner.lock().unwrap().send(SpawnReq { cmd, reply: tx });
        let child = match (sent, rx.await) {
            (Ok(()), Ok(Ok(c))) => c,
            (_, Ok(Err(e))) => return self.fail_start(&w, gen, format!("{}: {e}", self.binary.display())),
            _ => return self.fail_start(&w, gen, "the spawner is gone".into()),
        };
        drop(adopt_fd);
        drop(theirs);
        let pid = child.id();
        {
            let mut i = w.inner.lock().unwrap();
            i.pid = Some(pid);
            i.port = port;
            i.started = Some(Instant::now());
            i.ready_s = None;
            i.save = save_fd;
            i.control = ours;
            i.running_fp = Some(resolved.fingerprint.clone());
            i.pending_restart = false;
        }
        self.logs.line(&w.name, &format!("[manager] starting: pid {pid}, port {port}: {} {}", self.binary.display(), args.join(" ")));
        self.watch_child(w.clone(), gen, child);
        // The control socket's answering side (core/manager_protocol.h): ASK -> ALIVE. Ends when
        // the worker's end closes.
        if let Some(c) = w.inner.lock().unwrap().control.as_ref().and_then(|c| c.try_clone().ok()) {
            std::thread::spawn(move || {
                let mut buf = [0u8; 64];
                loop {
                    let n = unsafe { libc::recv(c.as_raw_fd(), buf.as_mut_ptr() as *mut libc::c_void, buf.len(), 0) };
                    if n <= 0 {
                        return;
                    }
                    if buf[..n as usize].contains(&ASK_BYTE.as_bytes()[0]) {
                        unsafe { libc::send(c.as_raw_fd(), ALIVE_BYTE.as_ptr() as *const libc::c_void, 1, libc::MSG_NOSIGNAL) };
                    }
                }
            });
        }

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
                i.ready_s = Some(t0.elapsed().as_secs_f64());
                drop(i);
                self.logs.line(&w.name, &format!("[manager] ready in {:.1} s", t0.elapsed().as_secs_f64()));
                w.bump();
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
        let (was, save, after) = {
            let mut i = w.inner.lock().unwrap();
            if i.gen != gen {
                return;
            }
            let was = i.state;
            let after = i.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            i.pid = None;
            i.state = State::Stopped;
            i.running_fp = None;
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
                i.failure = Some((format!("exited during startup ({}): {tail}", describe(status)), Instant::now()));
            }
            (was, i.save.take(), after)
        };
        // The hot cache: a complete save becomes the next start's adoption; anything else keeps
        // the previous one.
        let mut note = String::new();
        if let Some(fd) = save {
            let p = kvsave::peek(fd.as_raw_fd());
            if p.complete && p.served == *w.name {
                note = format!(
                    "; hot cache: {} entries, {} snapshots, {:.2} GiB handed to the next start",
                    p.entries,
                    p.snapshots,
                    p.file_bytes as f64 / (1u64 << 30) as f64
                );
                let mut i = w.inner.lock().unwrap();
                i.adopt = Some(fd);
                i.last_save = Some(p);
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
    pub async fn stop(self: &Arc<Self>, w: &Arc<Worker>, why: &str) {
        let timeout = Duration::from_secs(self.cfg().manager.int("worker-stop-timeout-s") as u64);
        let mut rx = w.changed.subscribe();
        let (pid, gen) = {
            let mut i = w.inner.lock().unwrap();
            match (i.state, i.pid) {
                (State::Stopped, _) => return,
                (_, None) => (None, i.gen),
                (_, Some(p)) => {
                    i.state = State::Stopping;
                    // "A living manager stops you": the worker saves into the hot cache.
                    if let Some(c) = &i.control {
                        unsafe { libc::send(c.as_raw_fd(), STOP_BYTE.as_ptr() as *const libc::c_void, 1, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
                    }
                    (Some(p), i.gen)
                }
            }
        };
        w.bump();
        if let Some(pid) = pid {
            self.logs.line(&w.name, &format!("[manager] stopping ({why}): SIGTERM to {pid}"));
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        }
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if w.state() == State::Stopped {
                return;
            }
            tokio::select! {
                _ = rx.changed() => {}
                _ = tokio::time::sleep_until(deadline) => {
                    {
                        let i = w.inner.lock().unwrap();
                        if i.gen == gen {
                            if let Some(p) = i.pid {
                                self.logs.line(&w.name, &format!("[manager] still running after {} s: SIGKILL", timeout.as_secs()));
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
        for w in ws {
            let (fd, dir) = {
                let i = w.inner.lock().unwrap();
                let dir = i.resolved.as_ref().ok().and_then(|r| r.kv_save_dir());
                (i.adopt.as_ref().and_then(|f| f.try_clone().ok()), dir)
            };
            let (Some(fd), Some(dir)) = (fd, dir) else { continue };
            if !kvsave::peek(fd.as_raw_fd()).complete {
                continue;
            }
            match kvsave::persist(fd.as_raw_fd(), &dir, &w.name, true) {
                Ok(p) => self.logs.line(&w.name, &format!("[manager] hot cache written to {}", p.display())),
                Err(e) => self.logs.line(&w.name, &format!("[manager] hot cache not written: {e}")),
            }
        }
    }

    /// GET /manager/status.
    pub fn status(&self) -> serde_json::Value {
        use serde_json::json;
        let cfg = self.cfg();
        let mut ws = Vec::new();
        let mut hot = 0u64;
        for (k, w) in self.workers.read().unwrap().iter() {
            let i = w.inner.lock().unwrap();
            let adopt = i.adopt.as_ref().map(|f| kvsave::peek(f.as_raw_fd()));
            hot += adopt.as_ref().map(|p| p.resident_bytes).unwrap_or(0);
            ws.push(json!({
                "model": k,
                "use": i.use_,
                "state": i.state,
                "pid": i.pid,
                "port": if i.pid.is_some() { Some(i.port) } else { None },
                "uptime_s": i.started.filter(|_| i.pid.is_some()).map(|t| t.elapsed().as_secs_f64()),
                "ready_after_s": i.ready_s,
                "in_flight": i.in_flight,
                "held": i.held,
                "limit": self.limit(w, &i),
                "starts": i.starts,
                "last_exit": i.last_exit,
                "last_start_failure": i.failure.as_ref().map(|f| json!({"why": f.0, "ago_s": f.1.elapsed().as_secs()})),
                "restart_pending": i.pending_restart,
                "retiring": i.retire,
                "config_error": i.resolved.as_ref().err(),
                "hot_cache": adopt.map(|p| json!({
                    "complete": p.complete, "entries": p.entries, "snapshots": p.snapshots,
                    "file_bytes": p.file_bytes, "resident_bytes": p.resident_bytes,
                    "age_s": if p.complete { now_unix().saturating_sub(p.created_unix_ns / 1_000_000_000) as i64 } else { -1 },
                })),
            }));
        }
        json!({
            "manager": {
                "pid": std::process::id(),
                "protocol": PROTOCOL_VERSION,
                "worker_binary": self.binary,
                "protocol_error": *self.protocol_error.read().unwrap(),
                "config": cfg.path,
                "listen": cfg.manager.get("listen"),
                "hot_cache_bytes": hot,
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
