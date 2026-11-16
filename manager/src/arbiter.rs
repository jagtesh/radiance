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
    Some((t, t - u))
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
    let (status, j) = get(port, "/admin/mem", timeout)?;
    if status != 200 || !j.is_object() {
        return None;
    }
    let s = |v: &Value, k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let u = |v: &Value, k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
    let i = |v: &Value, k: &str| v.get(k).and_then(Value::as_i64).unwrap_or(0);
    let execs: Vec<String> = j.get("executors").and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    let has = |x: &str| execs.iter().any(|e| e == x);
    let mut g = EngineView { model: model.to_string(), in_flight: i(&j, "in_flight") as i32,
                             last_active_ns: u(&j, "last_active_ns"), ..Default::default() };
    let state = s(&j, "state");
    if state == "loading" || state == "exiting" {
        g.in_flight = g.in_flight.max(1);
    }
    let mut committed = 0i64;
    for x in j.get("extents").and_then(Value::as_array).into_iter().flatten() {
        let cls = match s(x, "class").as_str() { "slack" => CLASS_SLACK, "kv_idle" => CLASS_KV_IDLE, "cond" => CLASS_COND,
                                                 "weights" => CLASS_WEIGHTS, _ => policy::CLASS_WORKING };
        let e = policy::Extent {
            id: u(x, "id"), gen: u(x, "gen") as u32, cls,
            state: if s(x, "state") == "resident" { policy::STATE_RESIDENT } else { 1 },
            vram_bytes: i(x, "vram_bytes"), host_bytes: i(x, "host_bytes"), last_use_ns: u(x, "last_use_ns"),
            pins: u(x, "pins") as u32, clean: x.get("clean").and_then(Value::as_bool).unwrap_or(false),
            source: ["None", "HostStore", "SpillFile", "LayoutCache", "Container", "Rebuild"].iter()
                .position(|n| *n == s(x, "source")).unwrap_or(0) as u8,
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
            CLASS_WEIGHTS => (has("weights") && e.clean && (e.weight == policy::WEIGHT_LAYER || e.weight == policy::WEIGHT_MODEL_GROUP))
                || (e.weight == policy::WEIGHT_LORA_DELTA && has("lora")),
            _ => false,
        };
        if ok {
            g.extents.push(e);
        }
    }
    let resident = j.pointer("/tiers/vram/self/resident").and_then(Value::as_i64).unwrap_or(0);
    g.committed = committed.max(resident);
    Some((g, u(&j, "engine_epoch")))
}

/// The orders a plan makes, per engine (agent_board.cpp execute): the park order's items.
pub fn order_items(plan: &Plan, g: &EngineView, demander: bool) -> Vec<Value> {
    let (mut slack, mut state, mut arena, mut kv, mut cond, mut delta, mut wbytes) = (0i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0i64);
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
                if e.weight == policy::WEIGHT_LORA_DELTA {
                    delta += it.bytes;
                } else {
                    layers.push(if e.weight == policy::WEIGHT_MODEL_GROUP { -1 } else { e.owner_sub as i64 });
                    wbytes += it.bytes;
                }
            }
            _ => {}
        }
    }
    if demander {
        // A demander never parks its own layers, arena, conditioning or delta (what it is about to use).
        (arena, cond, delta, wbytes) = (0, 0, 0, 0);
        layers.clear();
    }
    let mut items = Vec::new();
    if slack > 0 { items.push(json!({"kind": "slack", "bytes": slack})) }
    if state > 0 { items.push(json!({"kind": "state_slots", "bytes": state})) }
    if kv > 0 { items.push(json!({"kind": "kv_idle", "older_than_ns": cutoff, "bytes": kv})) }
    if arena > 0 { items.push(json!({"kind": "arena", "bytes": arena})) }
    if cond > 0 { items.push(json!({"kind": "cond", "bytes": cond})) }
    if delta > 0 { items.push(json!({"kind": "lora_delta", "bytes": delta})) }
    if !layers.is_empty() { items.push(json!({"kind": "weights_tail", "layers": layers, "bytes": wbytes})) }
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

impl Manager {
    /// One claim (agent_board.cpp claim_sync's arbitration, from the manager's table).
    pub fn arbitrate(self: &Arc<Self>, claimer: &Arc<Worker>, id: &str, bytes: i64, why: &str, timeout: Duration) -> Outcome {
        use std::sync::atomic::Ordering::SeqCst;
        self.claims_arbitrating.fetch_add(1, SeqCst);
        let mut one = Some(self.arb_lock.lock().unwrap());   // one claim at a time
        let o = self.arbitrate_locked(&mut one, claimer, id, bytes, why, timeout);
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

    fn arbitrate_locked<'a>(self: &'a Arc<Self>, one: &mut Option<std::sync::MutexGuard<'a, ()>>, claimer: &Arc<Worker>, id: &str,
                        bytes: i64, why: &str, timeout: Duration) -> Outcome {
        let t0 = Instant::now();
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
            if t0.elapsed() > timeout {
                out.why = format!("no memory within {} s: {}", timeout.as_secs(), out.why);
                self.logs.line(&claimer.name, &format!("[manager] claim {id} refused: {}", out.why));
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
                std::thread::sleep(Duration::from_millis(cfg.settle_ms.max(50)));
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
                let (view, port, alive, running) = {
                    let i = w.inner.lock().unwrap();
                    // Held requests count: they run on this engine once let through (a yield that
                    // ends releases them; counting only the running ones parked an engine with a
                    // request on its way). The board counts an engine's waiting requests the same way.
                    (i.view.clone(), i.port, i.pid.is_some(), i.in_flight)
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
                    g.in_flight = g.in_flight.max(running as i32);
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
                    // A blocked engine waiting on a claim of its own cannot drain: this claim
                    // steps aside so that one is arbitrated (they would wait on each other).
                    if blocked.iter().all(|w| w.inner.lock().unwrap().claims_waiting > 0) {
                        if !stepped_aside {
                            self.logs.line(&claimer.name, &format!(
                                "[manager] claim {id}: {} waiting on a claim of its own; this claim steps aside",
                                blocked.iter().map(|w| w.name.to_string()).collect::<Vec<_>>().join(", ")));
                            stepped_aside = true;
                        }
                        *one = None;
                        std::thread::sleep(Duration::from_millis(200));
                        *one = Some(self.arb_lock.lock().unwrap());
                        continue;
                    }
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
                std::thread::sleep(Duration::from_millis(if rounds_short >= cfg.rounds.max(1) { cfg.poll_ms } else { cfg.free_poll_ms }));
                continue;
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
                let body = json!({"order_id": format!("{id}/m{seq}"), "claim_id": id, "arbiter": "manager",
                                  "model": &*claimer.name, "engine_epoch": epoch,
                                  "deadline_ms": cfg.park_deadline_ms, "items": items});
                let name = w.name.to_string();
                let dl = Duration::from_millis(cfg.park_deadline_ms + 2000);
                handles.push(std::thread::spawn(move || {
                    let r = post(port, "/admin/mem/park", &body, dl);
                    let freed = match &r {
                        Some((200, v)) => v.get("vram_freed").and_then(Value::as_i64).unwrap_or(0),
                        _ => 0,
                    };
                    let stale = matches!(&r, Some((409, v)) if v.get("reason").and_then(Value::as_str) == Some("stale_epoch"));
                    (name, planned, freed, r.map(|x| x.0), stale)
                }));
            }
            let mut round_freed = 0;
            let mut lines = Vec::new();
            let mut ordered: Vec<String> = Vec::new();
            for h in handles {
                let (name, planned, freed, status, stale) = h.join().unwrap();
                round_freed += freed;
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
            for sid in &plan.stop {
                let Some((g, port, w)) = views.iter().find(|v| v.0.id == *sid) else { continue };
                if *sid == 0 {
                    continue;
                }
                let (port, epoch) = port.unwrap();
                seq += 1;
                let body = json!({"order_id": format!("{id}/m{seq}"), "claim_id": id, "arbiter": "manager",
                                  "model": &*claimer.name, "engine_epoch": epoch});
                let r = post(port, "/admin/mem/exit", &body, Duration::from_millis(5000));
                if let Some((200, _)) = r {
                    exits += 1;
                    let until = Instant::now() + Duration::from_millis(cfg.exit_wait_ms);
                    while Instant::now() < until && w.inner.lock().unwrap().pid.is_some() {
                        std::thread::sleep(Duration::from_millis(cfg.free_poll_ms));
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
            while Instant::now() < until {
                free_now = vram(&cfg.device).map(|x| x.1).unwrap_or(free_now);
                if free_now >= expect {
                    break;
                }
                std::thread::sleep(Duration::from_millis(cfg.free_poll_ms));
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
                while Instant::now() < until && !ordered.iter().all(|n| fresh(n)) {
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            self.logs.line(&claimer.name, &format!("[manager] claim {id}: round {}: {}; card free {:.2} GiB{}", out.rounds,
                lines.join("; "), free_now as f64 / GIB, if short_by > 0 { format!(", short {:.2} GiB", short_by as f64 / GIB) } else { String::new() }));
            if short_by <= 0 {
                if cfg.settle_ms > 0 {
                    std::thread::sleep(Duration::from_millis(cfg.settle_ms));
                }
                break;
            }
            out.why = format!("after round {} short {:.2} GiB", out.rounds, short_by as f64 / GIB);
            rounds_short += 1;
            if rounds_short >= cfg.rounds.max(1) {
                self.claims_short.store(1, std::sync::atomic::Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(cfg.poll_ms));
            }
        }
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
