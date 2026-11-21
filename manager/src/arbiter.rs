//! The manager as the arbiter of VRAM claims (docs/MANAGER.md §12, §14): the only one. A worker
//! sends its claim here; the manager plans it with the ladder (policy.rs), carries the plan out
//! with orders to the engines (POST /admin/mem/park and /admin/mem/exit on their loopback ports),
//! waits for the card to show the memory free, and grants or refuses. Its rules: one claim at a
//! time, the need net of the headroom and of claims granted and not committed, the slack as
//! hysteresis only, engines whose orders gave back less than an eighth of their plan left out of
//! later rounds in three steps, the credit wait, the grant settle.
//!
//! Every threshold is a `[manager]` key (config.rs): none is read from a worker's options.

use crate::manager::{Manager, Worker};
use crate::policy::{self, EngineView, Plan, CLASS_COND, CLASS_KV_IDLE, CLASS_SLACK, CLASS_WEIGHTS};
use crate::config::Values;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Captured when the control message arrives, before arbitration can queue behind a peer.
#[derive(Clone, Copy)]
pub(crate) struct ClaimLifetime {
    pid: Option<u32>,
    demand_epoch: Option<u64>,
    at: Instant,
}
impl ClaimLifetime {
    pub(crate) fn capture(w: &Worker, request_bound: bool) -> Self {
        let i = w.inner.lock().unwrap();
        Self { pid: i.pid, demand_epoch: request_bound.then_some(i.demand_epoch), at: Instant::now() }
    }
    fn stopped(&self, w: &Worker, timeout: Duration) -> Option<&'static str> {
        let i = w.inner.lock().unwrap();
        if self.pid.is_none() || i.pid != self.pid { return Some("its claimer is gone"); }
        if self.demand_epoch.is_some_and(|epoch| epoch != i.demand_epoch || i.in_flight == 0) {
            return Some("request_cancelled: no live request still needs this claim");
        }
        if self.at.elapsed() >= timeout { return Some("claim timed out"); }
        None
    }
    fn pause(&self, w: &Worker, timeout: Duration, ms: u64) {
        let until = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < until && self.stopped(w, timeout).is_none() {
            std::thread::sleep(until.saturating_duration_since(Instant::now()).min(Duration::from_millis(10)));
        }
    }
}

const GIB: f64 = (1u64 << 30) as f64;

/// The arbitration's tunables: `[manager]` keys, every one (docs/MANAGER.md §14). Only the card
/// (`device`) is the claimer's: the one its engine measures (--mem-device).
#[derive(Debug, Clone)]
pub struct ArbCfg {
    pub device: String,
    pub vram_reserve: i64,
    pub watermark_fraction: f64,
    pub watermark_floor: i64,
    pub slack_fraction: f64,
    pub slack_cap: i64,
    pub rounds: i32,
    pub park_deadline_ms: u64,
    pub credit_ms: u64,
    pub settle_ms: u64,
    pub poll_ms: u64,
    pub exit_wait_ms: u64,
    pub yield_after_ms: u64,
    pub report_timeout_ms: u64,
    pub free_poll_ms: u64,
}

impl ArbCfg {
    pub fn from(m: &Values, device: &str, calib_free_credit_ms: f64) -> ArbCfg {
        let mib = |k: &str| m.int(k) << 20;
        ArbCfg {
            device: device.to_string(),
            vram_reserve: mib("mem-vram-reserve-mib"),
            watermark_fraction: m.float("mem-watermark-fraction"),
            watermark_floor: mib("mem-vram-watermark-floor-mib"),
            slack_fraction: m.float("mem-slack-fraction"),
            slack_cap: mib("mem-slack-cap-mib"),
            rounds: m.int("mem-arbitration-rounds") as i32,
            park_deadline_ms: m.int("mem-park-deadline-ms") as u64,
            credit_ms: (m.float("mem-credit-wait-multiple") * calib_free_credit_ms + m.int("mem-credit-wait-extra-ms") as f64) as u64,
            settle_ms: m.int("mem-grant-settle-ms") as u64,
            poll_ms: m.int("mem-arbiter-poll-ms") as u64,
            exit_wait_ms: m.int("mem-exit-wait-ms") as u64,
            yield_after_ms: m.int("mem-yield-after-ms") as u64,
            report_timeout_ms: m.int("mem-report-wait-ms") as u64,
            free_poll_ms: m.int("mem-free-poll-ms") as u64,
        }
    }
}

/// The card's VRAM (sysfs), bytes: (total, free). No device named: the first card with VRAM
/// (the engine's default, probe_vram).
pub fn vram(device: &str) -> Option<(i64, i64)> {
    if device.is_empty() {
        let mut cards: Vec<_> = std::fs::read_dir("/sys/class/drm").ok()?.flatten()
            .map(|e| e.path().join("device"))
            .filter(|p| p.join("mem_info_vram_total").exists())
            .collect();
        cards.sort();
        return vram(cards.first()?.to_str()?);
    }
    let rd = |n: &str| std::fs::read_to_string(format!("{device}/{n}")).ok()?.trim().parse::<i64>().ok();
    let (t, u) = (rd("mem_info_vram_total")?, rd("mem_info_vram_used")?);
    // What the compute driver will still give is less than total - used (pinned memory, its
    // page-table reserve), and it is the figure an engine's allocation is refused on.
    Some((t, driver_available(device).map_or(t - u, |a| a.min(t - u))))
}

/// What the compute driver (KFD) will still hand out on the card at sysfs directory `device`:
/// AMDKFD_IOC_AVAILABLE_MEMORY, the figure the engine checks before every allocation. None when
/// the card has no KFD node (another vendor, a test's fake card) or /dev/kfd cannot be opened.
pub fn driver_available(device: &str) -> Option<i64> {
    static KFD: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let minor = std::fs::read_dir(format!("{device}/drm")).ok()?.flatten()
        .find_map(|e| e.file_name().to_str()?.strip_prefix("renderD")?.parse::<u32>().ok())?;
    let gpu_id = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?.flatten().find_map(|e| {
        let props = std::fs::read_to_string(e.path().join("properties")).ok()?;
        let m = props.lines().find_map(|l| l.strip_prefix("drm_render_minor "))?.trim().parse::<u32>().ok()?;
        if m != minor { return None; }
        std::fs::read_to_string(e.path().join("gpu_id")).ok()?.trim().parse::<u32>().ok().filter(|g| *g != 0)
    })?;
    let fd = *KFD.get_or_init(|| unsafe { libc::open(c"/dev/kfd".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) });
    if fd < 0 { return None; }
    #[repr(C)]
    struct Args { available: u64, gpu_id: u32, pad: u32 }
    let mut a = Args { available: 0, gpu_id, pad: 0 };
    // _IOWR('K', 0x23, struct kfd_ioctl_get_available_memory_args)
    const REQ: libc::c_ulong = (3 << 30) | (16 << 16) | ((b'K' as libc::c_ulong) << 8) | 0x23;
    if unsafe { libc::ioctl(fd, REQ as _, &mut a) } < 0 { return None; }
    Some(a.available as i64)
}

/// POST to a worker's loopback port, no X-Forwarded-For (the engines' control routes are loopback
/// only). (status, JSON body).
pub fn post(port: u16, path: &str, body: &Value, timeout: Duration) -> Option<(u16, Value)> {
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    let b = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut out = Vec::new();
    s.read_to_end(&mut out).ok()?;
    let t = String::from_utf8_lossy(&out);
    let status = t.split(' ').nth(1)?.parse().ok()?;
    let body = t.split("\r\n\r\n").nth(1).unwrap_or("");
    Some((status, serde_json::from_str(body).unwrap_or(Value::Null)))
}

/// GET from a worker's loopback port: (status, JSON body).
pub fn get(port: u16, path: &str, timeout: Duration) -> Option<(u16, Value)> {
    let mut s = std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), timeout).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut out = Vec::new();
    s.read_to_end(&mut out).ok()?;
    let t = String::from_utf8_lossy(&out);
    let status = t.split(' ').nth(1)?.parse().ok()?;
    let body = t.split("\r\n\r\n").nth(1).unwrap_or("");
    Some((status, serde_json::from_str(body).unwrap_or(Value::Null)))
}

/// A peer's view from its own report (GET /admin/mem, refreshed by the engine), as the arbiter
/// reads it: the extents its executors can give back, committed as
/// at least its resident VRAM (an exit returns all of it), active while loading or exiting. None:
/// no answer (planned as active, nothing of it taken).
pub fn report_view(port: u16, model: &str, timeout: Duration) -> Option<(EngineView, u64)> {
    let (status, j) = get(port, crate::protocol::ROUTE_MEM, timeout)?;
    if status != 200 || !j.is_object() {
        return None;
    }
    Some(view_of_report(&j, model))
}

/// What the arbiter reads of a worker's report (core/manager_protocol.h ROUTE_MEM; the golden file
/// tests/data/protocol/golden.json holds one): the view, and the engine's epoch.
pub fn view_of_report(j: &Value, model: &str) -> (EngineView, u64) {
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let u = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    let i = |v: &Value, k: &str| v.get(k).and_then(Value::as_i64).unwrap_or(0);
    let execs: Vec<String> = j.get("executors").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let has = |x: &str| execs.iter().any(|e| e == x);
    let mut g = EngineView { model: model.to_string(), in_flight: i(j, "in_flight") as i32,
                             last_active_ns: u(j, "last_active_ns"), ..Default::default() };
    let state = s(j, "state");
    if state == "loading" || state == "exiting" {
        g.in_flight = g.in_flight.max(1);
    }
    let mut committed = 0i64;
    for x in j.get("extents").and_then(Value::as_array).into_iter().flatten() {
        // The class by its name in the contract's list (slack, kv_idle, cond, weights; else working).
        let cls = match crate::protocol::CLASS_NAMES.split(',').position(|n| n == s(x, "class")) {
            Some(0) => CLASS_SLACK, Some(1) => CLASS_KV_IDLE, Some(2) => CLASS_COND, Some(3) => CLASS_WEIGHTS,
            _ => policy::CLASS_WORKING,
        };
        let e = policy::Extent {
            id: u(x, "id"), gen: u(x, "gen") as u32, cls,
            state: if s(x, "state") == crate::protocol::STATE_RESIDENT { policy::STATE_RESIDENT } else { 1 },
            vram_bytes: i(x, "vram_bytes"), host_bytes: i(x, "host_bytes"), last_use_ns: u(x, "last_use_ns"),
            pins: u(x, "pins") as u32, clean: x.get("clean").and_then(Value::as_bool).unwrap_or(false),
            source: crate::protocol::SOURCE_NAMES.split(',').position(|n| n == s(x, "source")).unwrap_or(0) as u8,
            owner_sub: u(x, "owner_sub"), slack: u(x, "slack") as u8, weight: u(x, "weight") as u8,
            depth: u(x, "depth") as u32, last_restore_ns: u(x, "last_restore_ns"), ..Default::default()
        };
        committed += e.vram_bytes;
        // agent_board.cpp executable(): what its executors can give back.
        let ok = e.vram_bytes > 0 && match e.cls {
            CLASS_KV_IDLE => has("kv"),
            CLASS_SLACK => (has("kv") && (e.slack == policy::SLACK_KV_CHUNKS || e.slack == policy::SLACK_STATE_SLOTS))
                || (e.slack == 3 && has("arena")),
            CLASS_COND => has("cond"),
            CLASS_WEIGHTS => has("weights") && e.clean && (e.weight == policy::WEIGHT_LAYER || e.weight == policy::WEIGHT_MODEL_GROUP),
            _ => false,
        };
        if ok {
            g.extents.push(e);
        }
    }
    let resident = j.pointer("/tiers/vram/self/resident").and_then(Value::as_i64).unwrap_or(0);
    g.committed = committed.max(resident);
    let epoch = u(j, "engine_epoch");
    (g, epoch)
}

/// The park order's body (core/manager_protocol.h ROUTE_MEM_PARK).
pub fn park_order(order_id: &str, claim_id: &str, model: &str, engine_epoch: u64, deadline_ms: u64, items: Vec<Value>) -> Value {
    json!({"order_id": order_id, "claim_id": claim_id, "arbiter": "manager", "model": model,
           "engine_epoch": engine_epoch, "deadline_ms": deadline_ms, "items": items})
}

/// The exit order's body (ROUTE_MEM_EXIT).
pub fn exit_order(order_id: &str, claim_id: &str, model: &str, engine_epoch: u64) -> Value {
    json!({"order_id": order_id, "claim_id": claim_id, "arbiter": "manager", "model": model, "engine_epoch": engine_epoch})
}

/// What a park order's answer gave back: the VRAM freed of a 200, nothing of anything else.
pub fn park_freed(r: &Option<(u16, Value)>) -> i64 {
    match r {
        Some((200, v)) => v.get("vram_freed").and_then(Value::as_i64).unwrap_or(0),
        _ => 0,
    }
}

/// The order was planned over an older report of the engine: 409 stale_epoch.
pub fn park_stale(r: &Option<(u16, Value)>) -> bool {
    matches!(r, Some((409, v)) if v.get("reason").and_then(Value::as_str) == Some(crate::protocol::REASON_STALE_EPOCH))
}

/// "GRANT <id> <bytes> <rounds> <exits> <freed> <why>\n" or "REFUSE <id> <shortfall> <why>\n".
pub fn claim_answer(id: &str, bytes: i64, o: &Outcome) -> String {
    use crate::protocol::{GRANT, REFUSE};
    if o.granted {
        format!("{GRANT} {id} {bytes} {} {} {} {}\n", o.rounds, o.exits, o.freed, o.why.replace('\n', " "))
    } else {
        format!("{REFUSE} {id} {} {}\n", o.shortfall, o.why.replace('\n', " "))
    }
}

/// "PRESSURE vram <level>\n".
pub fn pressure_line(level: &str) -> String {
    format!("{} vram {level}\n", crate::protocol::PRESSURE)
}

/// The orders a plan makes, per engine (agent_board.cpp execute): the park order's items.
pub fn order_items(plan: &Plan, g: &EngineView, demander: bool) -> Vec<Value> {
    let (mut slack, mut state, mut arena, mut kv, mut cond, mut wbytes) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
    let mut cutoff = 0u64;
    let mut layers: Vec<i64> = Vec::new();
    for it in plan.items.iter().filter(|it| it.engine == g.id) {
        let Some(e) = g.extents.iter().find(|e| e.id == it.extent) else { continue };
        match it.cls {
            CLASS_KV_IDLE => {
                kv += it.bytes;
                cutoff = cutoff.max(e.last_use_ns);
            }
            CLASS_SLACK => match e.slack {
                policy::SLACK_STATE_SLOTS => state += it.bytes,
                3 => arena += it.bytes,
                _ => slack += it.bytes,
            },
            CLASS_COND => cond += it.bytes,
            CLASS_WEIGHTS => {
                layers.push(if e.weight == policy::WEIGHT_MODEL_GROUP { -1 } else { e.owner_sub as i64 });
                wbytes += it.bytes;
            }
            _ => {}
        }
    }
    if demander {
        // A demander never parks its own layers, arena or conditioning (what it is about to use).
        (arena, cond, wbytes) = (0, 0, 0);
        layers.clear();
    }
    let mut items = Vec::new();
    if slack > 0 { items.push(json!({"kind": crate::protocol::ITEM_SLACK, "bytes": slack})) }
    if state > 0 { items.push(json!({"kind": crate::protocol::ITEM_STATE_SLOTS, "bytes": state})) }
    if kv > 0 { items.push(json!({"kind": crate::protocol::ITEM_KV_IDLE, "older_than_ns": cutoff, "bytes": kv})) }
    if arena > 0 { items.push(json!({"kind": crate::protocol::ITEM_ARENA, "bytes": arena})) }
    if cond > 0 { items.push(json!({"kind": crate::protocol::ITEM_COND, "bytes": cond})) }
    if !layers.is_empty() { items.push(json!({"kind": crate::protocol::ITEM_WEIGHTS_TAIL, "layers": layers, "bytes": wbytes})) }
    items
}

/// A grant the card may not show yet (Q).
#[derive(Debug, Clone)]
pub struct Grant {
    pub bytes: i64,
    pub at: Instant,
    pub worker: String,
    pub free_at: i64,
    pub startup: bool,
    pub done: bool,
}

pub struct Outcome {
    pub granted: bool,
    pub rounds: i32,
    pub exits: i32,
    pub freed: i64,
    pub shortfall: i64,
    pub why: String,
}

// The only override of the manager's conservative HTTP activity count. Keeping this in the
// production path makes its complete input-state matrix testable without a duplicate planner.
fn reconcile_activity(g: &mut EngineView, requests: usize, waiting_claims: usize, fresh_report: bool) {
    g.exit_protected = requests > 0;
    g.claim_queued |= waiting_claims > 0;
    if !fresh_report { g.in_flight = g.in_flight.max(1); }
    if !(fresh_report && waiting_claims > 0 && g.in_flight == 0) {
        g.in_flight = g.in_flight.max(requests as i32);
    }
}

impl Manager {
    /// One claim (agent_board.cpp claim_sync's arbitration, from the manager's table).
    pub(crate) fn arbitrate(self: &Arc<Self>, claimer: &Arc<Worker>, id: &str, bytes: i64, why: &str,
                            timeout: Duration, lifetime: ClaimLifetime) -> Outcome {
        use std::sync::atomic::Ordering::SeqCst;
        self.claims_arbitrating.fetch_add(1, SeqCst);
        let mut one = self.claim_lock(claimer, &lifetime, timeout);
        let o = if one.is_some() { self.arbitrate_locked(&mut one, claimer, id, bytes, why, timeout, &lifetime) }
                else { Outcome { granted:false, rounds:0, exits:0, freed:0, shortfall:0,
                                 why:lifetime.stopped(claimer, timeout).unwrap_or("claim cancelled").into() } };
        drop(one);
        self.claims_arbitrating.fetch_sub(1, SeqCst);
        self.claims_short.store(0, SeqCst);
        // The engines that yielded for this claim admit again.
        let ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
        for w in ws {
            let ended = {
                let mut i = w.inner.lock().unwrap();
                if i.yielding.as_deref() == Some(id) { i.yielding = None; true } else { false }
            };
            if ended {
                self.logs.line(&w.name, &format!("[manager] yielding ended: claim {id} {}", if o.granted { "granted" } else { "refused" }));
                w.bump();
            }
        }
        o
    }

    fn claim_lock<'a>(&'a self, claimer: &Worker, lifetime: &ClaimLifetime, timeout: Duration)
        -> Option<std::sync::MutexGuard<'a, ()>> {
        while lifetime.stopped(claimer, timeout).is_none() {
            match self.arb_lock.try_lock() {
                Ok(g) => return Some(g),
                Err(std::sync::TryLockError::WouldBlock) => lifetime.pause(claimer, timeout, 10),
                Err(std::sync::TryLockError::Poisoned(_)) => panic!("arbiter lock poisoned"),
            }
        }
        None
    }

    fn arbitrate_locked<'a>(self: &'a Arc<Self>, one: &mut Option<std::sync::MutexGuard<'a, ()>>, claimer: &Arc<Worker>, id: &str,
                        bytes: i64, why: &str, timeout: Duration, lifetime: &ClaimLifetime) -> Outcome {
        let t0 = lifetime.at;
        let mcfg = self.cfg();
        let (cfg, calib, params) = {
            let i = claimer.inner.lock().unwrap();
            match i.resolved.as_ref() {
                Ok(r) => {
                    let c = crate::manager::load_calib(r);
                    let credit = crate::manager::calib_free_credit_ms(r);
                    (ArbCfg::from(&mcfg.manager, r.get("--mem-device").unwrap_or(""), credit), c, crate::manager::params_of(&mcfg.manager))
                }
                Err(_) => return Outcome { granted: true, rounds: 0, exits: 0, freed: 0, shortfall: 0, why: "no options".into() },
            }
        };
        let mut out = Outcome { granted: false, rounds: 0, exits: 0, freed: 0, shortfall: 0, why: String::new() };
        let Some((total, _)) = vram(&cfg.device) else {
            out.granted = true;
            out.why = "the card's memory is unreadable".into();
            return out;
        };
        if bytes > total - cfg.vram_reserve {
            out.shortfall = bytes - (total - cfg.vram_reserve);
            out.why = format!("{:.2} GiB is more than the card less the reserve", bytes as f64 / GIB);
            return out;
        }
        let mut exhausted: BTreeMap<String, i32> = BTreeMap::new();
        // §3.5 yields: when the claim began waiting on active engines; those whose yield failed.
        let mut blocked_since: Option<Instant> = None;
        let mut yield_failed: std::collections::BTreeSet<String> = Default::default();
        let mut stepped_aside = false;
        let mut rounds_short = 0;
        let mut seq = 0u64;
        let mut own;
        loop {
            if let Some(reason) = lifetime.stopped(claimer, timeout) {
                out.why = reason.into();
                self.logs.line(&claimer.name, &format!("[manager] claim {id} dropped: {reason}"));
                return out;
            }
            let (_, free) = vram(&cfg.device).unwrap_or((total, 0));
            let q = self.committing(&claimer.name, free);
            let headroom = free - cfg.vram_reserve - q;
            let watermark = cfg.watermark_floor.max((cfg.watermark_fraction * total as f64) as i64);
            // Phase 3e: a start maps the worker's own idle VRAM blocks again instead of committing
            // their bytes: they are on the card already, so the startup claim does not need them.
            own = if why.starts_with("the startup of") { (self.own_idle_vram(claimer) as i64).min(bytes) } else { 0 };
            let need = bytes - own - headroom;
            if need <= 0 {
                break;
            }
            // Phase 3e: VRAM blocks no worker maps (stopped models' weights) go first: free. Never
            // the claimer's own under its current options.
            let idle_freed = self.release_idle_vram(claimer, (need + cfg.vram_reserve).max(0) as u64);
            if idle_freed > 0 {
                self.logs.line(&claimer.name, &format!("[manager] claim {id}: {:.2} GiB of idle VRAM blocks released", idle_freed as f64 / GIB));
                lifetime.pause(claimer, timeout, cfg.settle_ms.max(50));
                continue;
            }
            // A yielding engine that drained while requests arrived cannot stop without losing
            // them: its yield ends and this claim no longer waits on it (the arbitration's rule).
            for w in self.workers.read().unwrap().values() {
                let failed = {
                    let mut i = w.inner.lock().unwrap();
                    if i.yielding.as_deref() == Some(id) && i.in_flight == i.held && i.held > 0 {
                        i.yielding = None;
                        true
                    } else {
                        false
                    }
                };
                if failed {
                    yield_failed.insert(w.name.to_string());
                    self.logs.line(&w.name, &format!("[manager] yielding ended: requests arrived while it drained (claim {id})"));
                    w.bump();
                }
            }
            // The views: the claimer as engine 0, the others in model order; exhausted ones filtered.
            let ws: Vec<Arc<Worker>> = self.workers.read().unwrap().values().cloned().collect();
            // The other workers' own reports, read now in parallel: a
            // pushed view can be one sent while the engine ran (layers pinned, arena working).
            let reports: BTreeMap<String, Option<(EngineView, u64)>> = std::thread::scope(|sc| {
                let hs: Vec<_> = ws.iter().filter(|w| !Arc::ptr_eq(w, claimer)).filter_map(|w| {
                    let (port, alive) = { let i = w.inner.lock().unwrap(); (i.port, i.pid.is_some() && i.state == crate::manager::State::Ready) };
                    alive.then(|| {
                        let (n, t) = (w.name.to_string(), Duration::from_millis(cfg.report_timeout_ms));
                        sc.spawn(move || (n.clone(), report_view(port, &n, t)))
                    })
                }).collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut views: Vec<(EngineView, Option<(u16, u64)>, Arc<Worker>)> = Vec::new();
            let mut next_id = 1;
            for w in ws {
                let me = Arc::ptr_eq(&w, claimer);
                let (view, port, alive, running, claims_waiting) = {
                    let i = w.inner.lock().unwrap();
                    // Held requests count: they run on this engine once let through (a yield that
                    // ends releases them; counting only the running ones parked an engine with a
                    // request on its way). The board counts an engine's waiting requests the same way.
                    (i.view.clone(), i.port, i.pid.is_some(), i.in_flight, i.claims_waiting)
                };
                if !alive {
                    continue;
                }
                let (mut g, rep_epoch) = if me {
                    let Some((g, _)) = view else { continue };
                    let e = g.engine_epoch;
                    (g, e)
                } else {
                    match reports.get(&*w.name) {
                        Some(Some((g, e))) => (g.clone(), *e),
                        // No answer, or not ready: active, nothing of it planned (§5.4).
                        _ => {
                            let mut g = view.map(|v| v.0).unwrap_or_default();
                            g.model = w.name.to_string();
                            g.extents.clear();
                            g.in_flight = g.in_flight.max(1);
                            let e = g.engine_epoch;
                            (g, e)
                        }
                    }
                };
                g.engine_epoch = rep_epoch;
                // Active by the requests the manager has admitted and not seen finish (exact and
                // immediate; the engine's own report lags by its publish interval).
                // The larger of the manager's count and the engine's own: an engine counts itself
                // active for mem-activate-hold-ms after a request (and its layers stay pinned in
                // the report sent while it ran), where the manager's count is already 0.
                if !me {
                    // A pre-admission allocation can hold an HTTP request without running
                    // inference. A fresh idle report permits parking while it waits on memory.
                    // A busy/missing report stays active; any pending HTTP request forbids exit.
                    let fresh = reports.get(&*w.name).is_some_and(|r| r.is_some());
                    reconcile_activity(&mut g, running, claims_waiting, fresh);
                }
                g.id = if me { 0 } else { next_id };
                if !me {
                    next_id += 1;
                }
                if let Some(lvl) = exhausted.get(&*w.name) {
                    g.extents.retain(|e| !(*lvl >= 3 || e.cls == CLASS_SLACK || (*lvl >= 2 && e.cls == CLASS_KV_IDLE)));
                }
                let epoch = g_epoch(&g);
                views.push((g, Some((port, epoch)), w));
            }
            views.sort_by_key(|v| v.0.id);
            let ev: Vec<EngineView> = views.iter().map(|v| v.0.clone()).collect();
            let slack = ((cfg.slack_fraction * watermark.max(0) as f64) as i64).min(cfg.slack_cap);
            let now = board_now_ns();
            let mut plan = policy::plan_vram(need + slack, 0, &ev, &calib, &params, now, true);
            if !plan.stop.is_empty() || plan.shortfall > 0 {
                let bare = policy::plan_vram(need, 0, &ev, &calib, &params, now, true);
                if bare.shortfall == 0 && bare.stop.is_empty() {
                    plan = bare;
                }
            }
            if plan.shortfall > 0 || (plan.items.is_empty() && plan.stop.is_empty()) {
                out.why = format!("short {:.2} GiB, the plan covers {:.2} GiB", need as f64 / GIB, plan.freed as f64 / GIB);
                // A starting worker cannot report extents yet. Do not derive claim dependencies
                // solely from the victim plan: its queued carve may need to finish bring-up first.
                let queued: Vec<String> = self.workers.read().unwrap().values()
                    .filter(|w| !Arc::ptr_eq(w, claimer))
                    .filter(|w| { let i=w.inner.lock().unwrap(); i.pid.is_some() && i.claims_waiting > 0 })
                    .map(|w| w.name.to_string()).collect();
                if !queued.is_empty() {
                    if !stepped_aside {
                        self.logs.line(&claimer.name, &format!(
                            "[manager] claim {id}: {} waiting on a claim of its own; this claim steps aside",
                            queued.join(", ")));
                        stepped_aside = true;
                    }
                    *one = None;
                    lifetime.pause(claimer, timeout, 200);
                    *one = self.claim_lock(claimer, lifetime, timeout);
                    if one.is_none() { out.why = lifetime.stopped(claimer, timeout).unwrap_or("claim cancelled").into(); return out; }
                    continue;
                }
                // §3.5: the active engines a plan over idle ones would need; after
                // mem-yield-after-ms they yield (new requests held, running ones finish).
                let hyp: Vec<EngineView> = ev.iter().cloned().map(|mut e| { if e.id != 0 { e.in_flight = 0 } e }).collect();
                let h = policy::plan_vram(need + slack, 0, &hyp, &calib, &params, now, true);
                let mut need_ids: std::collections::BTreeSet<i32> = h.stop.iter().copied().collect();
                need_ids.extend(h.items.iter().map(|it| it.engine));
                let blocked: Vec<&Arc<Worker>> = views.iter()
                    .filter(|v| v.0.id != 0 && v.0.in_flight > 0 && need_ids.contains(&v.0.id) && !yield_failed.contains(&*v.2.name))
                    .map(|v| &v.2).collect();
                if blocked.is_empty() {
                    blocked_since = None;
                } else {
                    let since = *blocked_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= Duration::from_millis(cfg.yield_after_ms) {
                        for w in &blocked {
                            let started = {
                                let mut i = w.inner.lock().unwrap();
                                if i.yielding.is_none() { i.yielding = Some(id.to_string()); true } else { false }
                            };
                            if started {
                                self.logs.line(&w.name, &format!(
                                    "[manager] yielding: claim {id} by {} ({:.2} GiB) needs this engine; new requests are held until the running ones finish",
                                    claimer.name, bytes as f64 / GIB));
                                w.bump();
                            }
                        }
                    }
                }
                rounds_short += 1;
                if rounds_short >= cfg.rounds.max(1) {
                    self.claims_short.store(1, std::sync::atomic::Ordering::SeqCst);
                }
                lifetime.pause(claimer, timeout, if rounds_short >= cfg.rounds.max(1) { cfg.poll_ms } else { cfg.free_poll_ms });
                continue;
            }
            if let Err(e)=policy::validate_vram_plan(&plan,0,&ev) {
                out.why=format!("unsafe reclamation plan rejected: {e}");
                out.shortfall=need.max(0);
                self.logs.line(&claimer.name,&format!("[manager] claim {id}: {}",out.why));
                return out;
            }
            // Orders: park orders in parallel, then exits one by one.
            let mut took = Vec::new();
            for it in &plan.items {
                let m = ev.iter().find(|g| g.id == it.engine).map(|g| g.model.clone()).unwrap_or_default();
                took.push(format!("rung {} {} {:.2} GiB", policy::RUNG_NAMES[it.rung as usize], m, it.bytes as f64 / GIB));
            }
            self.logs.line(&claimer.name, &format!(
                "[manager] claim {id}: free {:.2} GiB, headroom {:.2} GiB (committing {:.2}): need {:.2} + {:.2} slack; plan: {}{}",
                free as f64 / GIB, headroom as f64 / GIB, q as f64 / GIB, need as f64 / GIB, slack as f64 / GIB,
                took.join(", "),
                if plan.stop.is_empty() { String::new() } else {
                    format!("; exit {:?}", plan.stop.iter().map(|s| ev.iter().find(|g| g.id == *s).map(|g| g.model.clone()).unwrap_or_default()).collect::<Vec<_>>())
                }));
            let mut handles = Vec::new();
            for (g, port, w) in &views {
                if plan.stop.contains(&g.id) {
                    continue;
                }
                let items = order_items(&plan, g, g.id == 0);
                if items.is_empty() {
                    continue;
                }
                let planned: i64 = plan.items.iter().filter(|it| it.engine == g.id).map(|it| it.bytes).sum();
                let (port, epoch) = port.unwrap();
                seq += 1;
                let body = park_order(&format!("{id}/m{seq}"), id, &claimer.name, epoch, cfg.park_deadline_ms, items);
                let name = w.name.to_string();
                let dl = Duration::from_millis(cfg.park_deadline_ms + 2000);
                handles.push(std::thread::spawn(move || {
                    let r = post(port, crate::protocol::ROUTE_MEM_PARK, &body, dl);
                    let freed = park_freed(&r);
                    let stale = park_stale(&r);
                    (name, planned, freed, r.map(|x| x.0), stale)
                }));
            }
            let mut round_freed = 0;
            let mut lines = Vec::new();
            let mut ordered: Vec<String> = Vec::new();
            for h in handles {
                while !h.is_finished() {
                    if let Some(reason) = lifetime.stopped(claimer, timeout) {
                        // Already-issued park copies finish safely; this abandoned claim neither
                        // waits for them nor receives a grant based on their eventual result.
                        out.why=reason.into(); return out;
                    }
                    lifetime.pause(claimer, timeout, 10);
                }
                let (name, planned, freed, status, stale) = h.join().unwrap();
                round_freed += freed;
                self.count_order("park", match status { Some(200) => "ok", Some(409) if stale => "stale", Some(_) => "refused", None => "unanswered" });
                self.park_freed.fetch_add(freed, std::sync::atomic::Ordering::SeqCst);
                ordered.push(name.clone());
                lines.push(match status {
                    Some(200) => format!("{name} parked {:.2} GiB", freed as f64 / GIB),
                    Some(409) if stale => format!("{name}: the order was planned over an older report (409), re-planned"),
                    Some(s) => format!("{name}: park order answered {s}"),
                    None => format!("{name}: no answer to the park order"),
                });
                // A stale order says nothing about what the engine can give (the arbiter re-reads its
                // reports each round; here the next round waits for a fresh one).
                if planned > 0 && freed * 8 < planned && !stale {
                    let l = exhausted.entry(name).or_default();
                    *l += 1;
                }
            }
            let round_end = Instant::now();
            let mut exits = 0;
            if let Some(reason) = lifetime.stopped(claimer, timeout) { out.why=reason.into(); return out; }
            for sid in &plan.stop {
                let Some((g, port, w)) = views.iter().find(|v| v.0.id == *sid) else { continue };
                if *sid == 0 {
                    continue;
                }
                let (port, epoch) = port.unwrap();
                seq += 1;
                let body = exit_order(&format!("{id}/m{seq}"), id, &claimer.name, epoch);
                let r = post(port, crate::protocol::ROUTE_MEM_EXIT, &body, Duration::from_millis(5000));
                self.count_order("exit", match &r { Some((200, _)) => "ok", Some(_) => "refused", None => "unanswered" });
                if let Some((200, _)) = r {
                    exits += 1;
                    let until = Instant::now() + Duration::from_millis(cfg.exit_wait_ms);
                    while lifetime.stopped(claimer, timeout).is_none() && Instant::now() < until && w.inner.lock().unwrap().pid.is_some() {
                        lifetime.pause(claimer, timeout, cfg.free_poll_ms);
                    }
                    lines.push(format!("{} exited", g.model));
                } else if let Some((409, v)) = &r {
                    // Active (a request in flight or within its activate hold): says nothing about
                    // what it can give; the next plan reads its fresh report.
                    let why = v.get("reason").and_then(Value::as_str).unwrap_or("refused").to_string();
                    lines.push(format!("{}: the exit order was refused ({why})", g.model));
                    ordered.push(w.name.to_string());
                } else {
                    lines.push(format!("{}: the exit order was refused", g.model));
                    let l = exhausted.entry(w.name.to_string()).or_default();
                    *l = 3;
                }
            }
            out.exits += exits;
            out.freed += round_freed;
            out.rounds += 1;
            // The freed memory, measured.
            let want_free = bytes + cfg.vram_reserve + q;
            let expect = if exits == 0 { want_free.min(free + round_freed) } else { want_free };
            let until = Instant::now() + Duration::from_millis(cfg.credit_ms);
            let mut free_now = free;
            while lifetime.stopped(claimer, timeout).is_none() && Instant::now() < until {
                free_now = vram(&cfg.device).map(|x| x.1).unwrap_or(free_now);
                if free_now >= expect {
                    break;
                }
                lifetime.pause(claimer, timeout, cfg.free_poll_ms);
            }
            let short_by = (want_free - free_now).max(0);
            // The next plan reads the engines' reports after their parks: a park changes the
            // engine's epoch and extents, and an order over the older report is refused (409).
            if short_by > 0 {
                let since = Instant::now();
                let until = since + Duration::from_millis(2000);
                let fresh = |n: &str| self.workers.read().unwrap().get(n)
                    .map(|w| w.inner.lock().unwrap().view.as_ref().map(|v| v.1 >= round_end).unwrap_or(true))
                    .unwrap_or(true);
                while lifetime.stopped(claimer, timeout).is_none() && Instant::now() < until && !ordered.iter().all(|n| fresh(n)) {
                    lifetime.pause(claimer, timeout, 20);
                }
            }
            self.logs.line(&claimer.name, &format!("[manager] claim {id}: round {}: {}; card free {:.2} GiB{}", out.rounds,
                lines.join("; "), free_now as f64 / GIB, if short_by > 0 { format!(", short {:.2} GiB", short_by as f64 / GIB) } else { String::new() }));
            if short_by <= 0 {
                if cfg.settle_ms > 0 {
                    lifetime.pause(claimer, timeout, cfg.settle_ms);
                }
                break;
            }
            out.why = format!("after round {} short {:.2} GiB", out.rounds, short_by as f64 / GIB);
            rounds_short += 1;
            if rounds_short >= cfg.rounds.max(1) {
                self.claims_short.store(1, std::sync::atomic::Ordering::SeqCst);
                lifetime.pause(claimer, timeout, cfg.poll_ms);
            }
        }
        if let Some(reason) = lifetime.stopped(claimer, timeout) { out.why=reason.into(); return out; }
        out.granted = true;
        out.why = if out.rounds == 0 {
            "the headroom covered it".into()
        } else {
            format!("{} rounds, {:.2} GiB given back, {} exits", out.rounds, out.freed as f64 / GIB, out.exits)
        };
        let free_at = vram(&cfg.device).map(|x| x.1).unwrap_or(0);
        // Phase 3e: the worker's own idle blocks are mapped again, not committed: the card's free
        // memory drops by the rest only, and no other claim may release them meanwhile.
        if own > 0 {
            self.reserve_own_vram(claimer);
            self.logs.line(&claimer.name, &format!("[manager] claim {id}: {:.2} GiB of it is this worker's own VRAM blocks, on the card already", own as f64 / GIB));
        }
        let bytes = bytes - own;
        self.grants.lock().unwrap().insert(id.to_string(), Grant { bytes, at: Instant::now(), worker: claimer.name.to_string(),
                                                                    free_at, startup: why.starts_with("the startup of"), done: false });
        self.logs.line(&claimer.name, &format!("[manager] claim {id} granted in {} ms: {} ({})", t0.elapsed().as_millis(), out.why, why));
        out
    }

    /// Grants the card does not show yet (Q): each counts until the card's free memory has dropped
    /// by its bytes since it was granted, at most 10 s. A runtime claim's DONE comes right after its
    /// grant, before the loop commits (krea2's LoRA-plane and layer-restore claims were granted one
    /// after the other against the same free memory, the planes' commit failed, and recomposing
    /// them on the host got krea2 OOM-killed). The claimer's own startup grant is left out: its
    /// KV-carve claim already counts what of it is still to commit (the arbitration's rule).
    fn count_order(&self, kind: &str, result: &str) {
        *self.orders.lock().unwrap().entry((kind.to_string(), result.to_string())).or_default() += 1;
    }

    pub(crate) fn committing(&self, claimer: &str, free_now: i64) -> i64 {
        let mut g = self.grants.lock().unwrap();
        g.retain(|_, v| v.at.elapsed() < Duration::from_secs(10) || (!v.done && v.at.elapsed() < Duration::from_secs(60)));
        let mut by_time: Vec<&Grant> = g.values().collect();
        by_time.sort_by_key(|v| v.at);
        // What the card shows committed since the oldest grant, spread over the grants in order.
        let mut seen = by_time.first().map(|o| (o.free_at - free_now).max(0)).unwrap_or(0);
        let mut q = 0;
        for v in by_time {
            let shown = seen.min(v.bytes);
            seen -= shown;
            if v.worker == claimer && v.startup {
                continue;
            }
            q += v.bytes - shown;
        }
        q
    }
}

fn g_epoch(g: &EngineView) -> u64 {
    g.engine_epoch
}

/// The board's clock: CLOCK_BOOTTIME in ns (core/mempress/clock.h now_ns), the time base of the
/// engines' reported last-use and last-active stamps.
pub fn board_now_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_BOOTTIME, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// The manager's side of what its arbiter and its workers must agree on (core/manager_protocol.h,
/// audit E45). tests/data/protocol/golden.json holds one of each body and line; the engine's test
/// (tests/manager_contract_test.cpp) writes the engine's half with the real agent and feeds it the
/// manager's half. Here the manager's half is built with the arbiter's own functions and the
/// engine's half is read with them. `RAD_CONTRACT_PRINT=1 cargo test contract_ -- --nocapture`
/// prints what the manager writes today.
#[cfg(test)]
mod contract_tests {
    #[test]
    fn activity_matrix_never_calls_busy_or_unreported_workers_idle() {
        for fresh in [false,true] { for requests in [0,1,3] { for waiting in [0,1,2] { for reported in [0,1,2] {
            let mut g=super::EngineView { in_flight:reported, ..Default::default() };
            super::reconcile_activity(&mut g,requests,waiting,fresh);
            let may_be_idle=fresh && reported==0 && (requests==0 || waiting>0);
            assert_eq!(g.in_flight==0,may_be_idle,"fresh={fresh} requests={requests} waiting={waiting} reported={reported}");
            assert_eq!(g.exit_protected,requests>0);
            assert_eq!(g.claim_queued,waiting>0);
        }}}}
    }

    use super::*;

    fn golden() -> Value {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/protocol/golden.json");
        serde_json::from_str(&std::fs::read_to_string(path).expect("tests/data/protocol/golden.json")).unwrap()
    }
    fn print() -> bool {
        std::env::var_os("RAD_CONTRACT_PRINT").is_some()
    }

    #[test]
    fn contract_the_file_is_this_protocol() {
        assert_eq!(golden()["protocol"], crate::protocol::PROTOCOL_VERSION);
    }

    #[test]
    fn contract_the_report_is_read_as_the_view_the_file_has() {
        let g = golden();
        let (v, epoch) = view_of_report(&g["report"], "m1");
        if print() {
            println!("\"report_view\": {}", serde_json::to_string(&v).unwrap());
        }
        assert_eq!(serde_json::to_value(&v).unwrap(), g["report_view"]);
        assert_eq!(epoch, g["report"]["engine_epoch"].as_u64().unwrap());
        // What it must have understood of the engine's names: one extent of each parkable class,
        // the layer clean from the layout cache, the working memory left out.
        assert_eq!(v.extents.iter().map(|e| e.cls).collect::<Vec<_>>(), [CLASS_WEIGHTS, CLASS_KV_IDLE, CLASS_SLACK]);
        assert!(v.extents[0].clean && v.extents[0].source == policy::SOURCE_LAYOUT_CACHE && v.extents[0].weight == policy::WEIGHT_LAYER);
        assert!(v.extents.iter().all(|e| e.state == policy::STATE_RESIDENT));
    }

    #[test]
    fn contract_the_extents_event_is_read_as_the_view_the_file_has() {
        let g = golden();
        let line = g["event_extents"].as_str().unwrap();
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(&f[..2], [crate::protocol::EVENT, crate::protocol::EVENT_EXTENTS]);
        // As serve_control hands it to event(): everything after the second word.
        let body = line.splitn(3, ' ').nth(2).unwrap().trim();
        let v: EngineView = serde_json::from_str(body).expect("the extents event");
        if print() {
            println!("\"event_view\": {}", serde_json::to_string(&v).unwrap());
        }
        assert_eq!(serde_json::to_value(&v).unwrap(), g["event_view"]);
        assert_eq!(v.extents.len(), 4);
    }

    #[test]
    fn contract_the_orders_are_the_files_and_the_replies_are_read() {
        let g = golden();
        let (mut v, epoch) = view_of_report(&g["report"], "m1");
        v.id = 1;
        let plan: Plan = serde_json::from_value(g["plan"].clone()).expect("plan");
        let park = park_order("c-200-1/m1", "c-200-1", "krea2", epoch, 4000, order_items(&plan, &v, false));
        let exit = exit_order("c-200-1/m3", "c-200-1", "krea2", epoch);
        if print() {
            println!("\"park_order\": {park}\n\"exit_order\": {exit}");
        }
        assert_eq!(park, g["park_order"]);
        assert_eq!(exit, g["exit_order"]);
        // The engine's answers, as the arbiter reads them.
        let planned: i64 = plan.items.iter().map(|i| i.bytes).sum();
        assert_eq!(park_freed(&Some((200, g["park_reply"].clone()))), planned);
        assert!(!park_stale(&Some((200, g["park_reply"].clone()))));
        assert_eq!(park_freed(&Some((409, g["park_stale_reply"].clone()))), 0);
        assert!(park_stale(&Some((409, g["park_stale_reply"].clone()))));
        assert_eq!(g["park_reply"]["engine_epoch"], epoch + 1);
        assert_eq!(g["exit_reply"]["state"], crate::protocol::REASON_EXITING);
    }

    #[test]
    fn contract_the_claim_lines_are_written_and_read_as_the_file_has_them() {
        let g = golden();
        let l = &g["lines"];
        let grant = claim_answer("c-100-1", 1 << 30, &Outcome { granted: true, rounds: 2, exits: 1, freed: 3 << 30, shortfall: 0,
                                                              why: "2 rounds, 3.00 GiB given back, 1 exit".into() });
        let refuse = claim_answer("c-100-1", 1 << 30, &Outcome { granted: false, rounds: 2, exits: 0, freed: 0, shortfall: 512 << 20,
                                                               why: "no memory within 120 s: after round 2\nshort 0.50 GiB".into() });
        if print() {
            println!("\"grant\": {}\n\"refuse\": {}\n\"pressure\": {}", json!(grant), json!(refuse), json!(pressure_line("high")));
        }
        assert_eq!(grant, l["grant"].as_str().unwrap());
        assert_eq!(refuse, l["refuse"].as_str().unwrap());
        assert_eq!(pressure_line("high"), l["pressure"].as_str().unwrap());
        // The worker's lines, as serve_control splits them.
        let claim = l["claim"].as_str().unwrap();
        let f: Vec<&str> = claim.split_whitespace().collect();
        assert_eq!(f[0], crate::protocol::CLAIM);
        assert_eq!(f[1], "c-100-1");
        assert_eq!(f[2].parse::<i64>().unwrap(), 1 << 30);
        assert_eq!(f[3..].join(" "), "a KV chunk the card refused");
        assert!(claim.ends_with('\n') && claim.matches('\n').count() == 1);
        let done: Vec<&str> = l["done"].as_str().unwrap().split_whitespace().collect();
        assert_eq!(done, [crate::protocol::DONE, "c-100-1"]);
    }
}
