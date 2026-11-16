//! The VRAM ladder (docs/MEMORY_PRESSURE.md §3.3, §8.2): the manager's plans (docs/MANAGER.md §12,
//! §14). Pure: every input is an argument. The manager is the only planner: the engines' C++
//! ladder this was ported from is gone (board retirement).
//!
//! tests/data/policy/vram_vectors.json holds random fleets with the plan the ladder makes for each
//! (written by the C++ ladder before it was removed, and frozen): this module's test computes the
//! same plans and requires identical items, rungs, bytes and stops, so a change of the rules shows
//! as a changed vector and has to be made on purpose.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const GIB: f64 = (1u64 << 30) as f64;

/// mp::Class (types.h): the ladder rank of what an extent holds.
pub const CLASS_SLACK: u8 = 0;
pub const CLASS_KV_IDLE: u8 = 1;
pub const CLASS_COND: u8 = 2;
pub const CLASS_WEIGHTS: u8 = 3;
pub const CLASS_WORKING: u8 = 9;
/// mp::State
pub const STATE_RESIDENT: u8 = 0;
/// mp::SlackKind
pub const SLACK_KV_CHUNKS: u8 = 1;
pub const SLACK_STATE_SLOTS: u8 = 2;
/// mp::WeightKind
pub const WEIGHT_LORA_DELTA: u8 = 1;
pub const WEIGHT_LORA_SLOTS: u8 = 2;
pub const WEIGHT_LAYER: u8 = 3;
pub const WEIGHT_MODEL_GROUP: u8 = 4;
/// mp::Source
pub const SOURCE_NONE: u8 = 0;
pub const SOURCE_HOST_STORE: u8 = 1;
pub const SOURCE_SPILL_FILE: u8 = 2;
pub const SOURCE_LAYOUT_CACHE: u8 = 3;
pub const SOURCE_CONTAINER: u8 = 4;
pub const SOURCE_REBUILD: u8 = 5;

/// One unit the engines move (mp::Extent), as a worker reports it.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Extent {
    pub id: u64,
    #[serde(default)]
    pub gen: u32,
    pub cls: u8,
    pub state: u8,
    #[serde(default)]
    pub tier: u8,
    pub vram_bytes: i64,
    #[serde(default)]
    pub host_bytes: i64,
    pub last_use_ns: u64,
    pub pins: u32,
    pub clean: bool,
    pub source: u8,
    #[serde(default)]
    pub owner_sub: u64,
    #[serde(default)]
    pub slack: u8,
    #[serde(default)]
    pub weight: u8,
    #[serde(default)]
    pub depth: u32,
    #[serde(default)]
    pub unit: i64,
    #[serde(default)]
    pub last_restore_ns: u64,
}

impl Extent {
    /// types.h parkable(): resident in VRAM, not pinned, not working.
    pub fn parkable(&self) -> bool {
        self.state == STATE_RESIDENT && self.pins == 0 && self.cls != CLASS_WORKING && self.vram_bytes > 0
    }
}

/// One engine as the arbiter sees it (mp::EngineView).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EngineView {
    /// Manager-local: parking preserves pending HTTP requests; exit does not. Never on the wire.
    #[serde(skip)]
    pub exit_protected: bool,
    /// The arbiter's id for it; a worker's own extents event carries none.
    #[serde(default)]
    pub id: i32,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub in_flight: i32,
    #[serde(default)]
    pub claim_queued: bool,
    #[serde(default)]
    pub last_active_ns: u64,
    #[serde(default)]
    pub committed: i64,
    /// The engine's epoch (orders carry it; a restarted engine refuses an older one's).
    #[serde(default)]
    pub engine_epoch: u64,
    pub extents: Vec<Extent>,
}

/// calib.json's facts (mp::Calib).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Calib {
    pub h2d_bps: i64,
    pub d2h_bps: i64,
    pub file_to_vram_bps: i64,
    pub container_to_vram_bps: i64,
    pub commit_us_per_gib: f64,
    pub map_call_us: f64,
    /// By source, in mp::Source order.
    pub restore_fixed_us: [i64; 6],
}

impl Default for Calib {
    /// calib.cpp defaults().
    fn default() -> Calib {
        Calib {
            h2d_bps: 10 << 30,
            d2h_bps: 10 << 30,
            file_to_vram_bps: (4.8 * GIB) as i64,
            container_to_vram_bps: (4.8 * GIB) as i64,
            commit_us_per_gib: 1000.0,
            map_call_us: 50.0,
            restore_fixed_us: [0, 50, 2000, 2000, 2000, 10_000_000],
        }
    }
}

impl Calib {
    pub fn bandwidth(&self, s: u8) -> i64 {
        match s {
            SOURCE_HOST_STORE => self.h2d_bps,
            SOURCE_SPILL_FILE | SOURCE_LAYOUT_CACHE => self.file_to_vram_bps,
            SOURCE_CONTAINER | SOURCE_REBUILD => self.container_to_vram_bps,
            _ => 0,
        }
    }
    pub fn commit_s(&self, bytes: i64, calls: i32) -> f64 {
        (self.commit_us_per_gib * bytes as f64 / GIB + self.map_call_us * (if calls > 0 { calls } else { 1 }) as f64) / 1e6
    }
    pub fn restore_s(&self, s: u8, bytes: i64) -> f64 {
        let bw = self.bandwidth(s);
        let fixed = self.restore_fixed_us.get(s as usize).copied().unwrap_or(0) as f64 / 1e6;
        if s == SOURCE_NONE || bytes <= 0 {
            return fixed;
        }
        (if bw > 0 { bytes as f64 / bw as f64 } else { 0.0 }) + fixed + self.commit_s(bytes, 1)
    }
    pub fn park_s(&self, clean: bool, bytes: i64) -> f64 {
        if clean || bytes <= 0 {
            return 0.0;
        }
        if self.d2h_bps > 0 { bytes as f64 / self.d2h_bps as f64 } else { 0.0 }
    }
}

/// The policy's tunables that the VRAM ladder reads (mp::PolicyParams).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Params {
    pub hold_min_s: f64,
    pub hold_multiple: f64,
    pub score_epsilon_s: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params { hold_min_s: 2.0, hold_multiple: 4.0, score_epsilon_s: 0.05 }
    }
}

/// A tier's pressure (docs/MEMORY_PRESSURE.md §3.2), as the manager tells its workers (PRESSURE).
/// H = free - reserve - claims granted and not yet committed; W = max(floor, fraction x capacity).
///   none      H >= W and no claim being arbitrated
///   low       0 <= H < W, or a claim being arbitrated that fits
///   high      H < 0: the ladder has to free memory
///   critical  a claim is past its rounds and still short: what can be parked did not cover it
pub fn pressure_level(capacity: i64, free: i64, reserve: i64, claims: i64, floor: i64, fraction: f64,
                      claim_exists: bool, short: bool) -> &'static str {
    let headroom = free - reserve - claims;
    let watermark = floor.max((fraction * capacity as f64) as i64);
    if short {
        "critical"
    } else if headroom < 0 {
        "high"
    } else if headroom >= watermark && !claim_exists {
        "none"
    } else {
        "low"
    }
}

/// The rungs, in ladder order (mp::Rung).
pub const RUNG_NAMES: [&str; 9] = ["0a", "0b", "1a", "1b", "1c", "2", "3a", "3b", "4"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PlanItem {
    pub engine: i32,
    pub extent: u64,
    pub cls: u8,
    pub rung: u8,
    pub bytes: i64,
    pub partial: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Plan {
    pub items: Vec<PlanItem>,
    pub stop: Vec<i32>,
    pub need: i64,
    pub freed: i64,
    pub shortfall: i64,
}

/// V(e) = idle / (restore + park + epsilon); 0 for a model with a queued claim or within T_hold of
/// the extent's last restore.
pub fn score(e: &Extent, bytes: i64, g: &EngineView, c: &Calib, p: &Params, now: u64) -> f64 {
    if g.claim_queued {
        return 0.0;
    }
    let rs = c.restore_s(e.source, bytes);
    if e.last_restore_ns > 0 && now >= e.last_restore_ns
        && ((now - e.last_restore_ns) as f64 / 1e9) < p.hold_min_s.max(p.hold_multiple * rs)
    {
        return 0.0;
    }
    let idle = if now > g.last_active_ns { (now - g.last_active_ns) as f64 / 1e9 } else { 0.0 };
    idle / (rs + c.park_s(e.clean, bytes) + p.score_epsilon_s)
}

#[derive(Clone, Copy)]
struct Cand<'a> {
    g: &'a EngineView,
    e: &'a Extent,
    rung: u8,
    avail: i64,
}

struct Builder {
    plan: Plan,
    remaining: i64,
    taken: BTreeMap<(i32, u64), i64>,
}

impl Builder {
    fn left_of(&self, g: &EngineView, e: &Extent) -> i64 {
        e.vram_bytes - self.taken.get(&(g.id, e.id)).copied().unwrap_or(0)
    }
    fn portion(&self, c: &Cand) -> i64 {
        if c.e.unit > 0 && c.avail > self.remaining {
            let u = c.e.unit;
            return c.avail.min((self.remaining + u - 1) / u * u);
        }
        c.avail
    }
    fn take(&mut self, c: &Cand) {
        let b = self.portion(c);
        if b <= 0 {
            return;
        }
        self.plan.items.push(PlanItem {
            engine: c.g.id,
            extent: c.e.id,
            cls: c.e.cls,
            rung: c.rung,
            bytes: b,
            partial: b < c.e.vram_bytes,
        });
        *self.taken.entry((c.g.id, c.e.id)).or_default() += b;
        self.plan.freed += b;
        self.remaining -= b;
    }
}

fn active(g: &EngineView) -> bool {
    g.in_flight > 0
}

fn gather<'a>(
    engines: &'a [EngineView],
    b: &Builder,
    rung: u8,
    eng_ok: fn(&EngineView, i32) -> bool,
    demander: i32,
    ext_ok: fn(&Extent) -> bool,
) -> Vec<Cand<'a>> {
    let mut out = Vec::new();
    for g in engines {
        if !eng_ok(g, demander) {
            continue;
        }
        for e in &g.extents {
            if !e.parkable() || !ext_ok(e) {
                continue;
            }
            let avail = b.left_of(g, e);
            if avail > 0 {
                out.push(Cand { g, e, rung, avail });
            }
        }
    }
    out
}

fn is_other(g: &EngineView, d: i32) -> bool {
    g.id != d && !active(g)
}
fn is_demander(g: &EngineView, d: i32) -> bool {
    g.id == d
}
fn is_demander_or_active(g: &EngineView, d: i32) -> bool {
    g.id == d || active(g)
}
fn is_active_other(g: &EngineView, d: i32) -> bool {
    g.id != d && active(g)
}
fn any_slack(e: &Extent) -> bool {
    e.cls == CLASS_SLACK
}
fn pool_slack(e: &Extent) -> bool {
    e.cls == CLASS_SLACK && (e.slack == SLACK_KV_CHUNKS || e.slack == SLACK_STATE_SLOTS)
}
fn kv_idle(e: &Extent) -> bool {
    e.cls == CLASS_KV_IDLE
}
fn cond(e: &Extent) -> bool {
    e.cls == CLASS_COND
}
fn clean_weights(e: &Extent) -> bool {
    e.cls == CLASS_WEIGHTS && e.clean
}
fn dirty_weights(e: &Extent) -> bool {
    e.cls == CLASS_WEIGHTS && !e.clean
}

/// Largest first, with the best-fit tail.
fn rung_largest(b: &mut Builder, mut cs: Vec<Cand>) {
    cs.sort_by(|x, y| y.avail.cmp(&x.avail).then(x.g.id.cmp(&y.g.id)).then(x.e.id.cmp(&y.e.id)));
    while b.remaining > 0 && !cs.is_empty() {
        let fit = (0..cs.len()).rev().find(|&i| cs[i].avail >= b.remaining);
        let pick = fit.unwrap_or(0);
        let c = cs.remove(pick);
        b.take(&c);
    }
}

/// Global LRU by conversation; deeper first inside one.
fn rung_lru(b: &mut Builder, mut cs: Vec<Cand>) {
    let mut recency: BTreeMap<(i32, u64), u64> = BTreeMap::new();
    for c in &cs {
        let r = recency.entry((c.g.id, c.e.owner_sub)).or_default();
        *r = (*r).max(c.e.last_use_ns);
    }
    cs.sort_by(|x, y| {
        let rx = recency[&(x.g.id, x.e.owner_sub)];
        let ry = recency[&(y.g.id, y.e.owner_sub)];
        rx.cmp(&ry)
            .then(x.g.id.cmp(&y.g.id))
            .then(x.e.owner_sub.cmp(&y.e.owner_sub))
            .then(y.e.depth.cmp(&x.e.depth))
            .then(x.e.id.cmp(&y.e.id))
    });
    for c in &cs {
        if b.remaining <= 0 {
            break;
        }
        b.take(c);
    }
}

fn weight_rank(e: &Extent) -> i32 {
    match e.weight {
        WEIGHT_LORA_DELTA => 0,
        WEIGHT_LORA_SLOTS => 1,
        WEIGHT_LAYER => 2,
        WEIGHT_MODEL_GROUP => 3,
        _ => 4,
    }
}

/// Victims by score; inside a model the delta, the deepest layers as a tail, then the model group.
fn rung_weights(b: &mut Builder, cs: Vec<Cand>, c: &Calib, p: &Params, now: u64) {
    let mut per: BTreeMap<i32, Vec<Cand>> = BTreeMap::new();
    for x in cs {
        per.entry(x.g.id).or_default().push(x);
    }
    for v in per.values_mut() {
        v.sort_by(|x, y| {
            weight_rank(x.e).cmp(&weight_rank(y.e)).then(y.e.owner_sub.cmp(&x.e.owner_sub)).then(x.e.id.cmp(&y.e.id))
        });
    }
    let mut next: BTreeMap<i32, usize> = BTreeMap::new();
    while b.remaining > 0 {
        let mut best: Option<Cand> = None;
        let mut best_v = -1.0f64;
        for (id, v) in &per {
            let i = next.get(id).copied().unwrap_or(0);
            if i >= v.len() {
                continue;
            }
            let x = v[i];
            let val = score(x.e, x.avail, x.g, c, p, now);
            let better = match &best {
                None => true,
                Some(bb) => {
                    val > best_v
                        || (val == best_v
                            && (x.g.last_active_ns < bb.g.last_active_ns
                                || (x.g.last_active_ns == bb.g.last_active_ns && x.g.id < bb.g.id)))
                }
            };
            if better {
                best = Some(x);
                best_v = val;
            }
        }
        let Some(bb) = best else { break };
        b.take(&bb);
        *next.entry(bb.g.id).or_default() += 1;
    }
}

/// Fail closed before sending any order if a planner regression violates the executor contract.
/// This is independent of the plan's success/shortfall: it validates what would actually be ordered.
pub fn validate_vram_plan(plan: &Plan, demander: i32, engines: &[EngineView]) -> Result<(), String> {
    let mut taken: BTreeMap<(i32,u64),i64> = BTreeMap::new();
    let mut stopped=std::collections::BTreeSet::new();
    for id in &plan.stop {
        let g=engines.iter().find(|g|g.id==*id).ok_or("stop names unknown worker")?;
        if *id==demander || g.in_flight>0 || g.exit_protected || !stopped.insert(*id) {
            return Err("stop would discard pending work or repeat an exit".into());
        }
    }
    for item in &plan.items {
        let g=engines.iter().find(|g|g.id==item.engine).ok_or("park names unknown worker")?;
        let e=g.extents.iter().find(|e|e.id==item.extent).ok_or("park names unknown extent")?;
        if item.bytes<=0 || item.cls!=e.cls || !e.parkable() {
            return Err("park names pinned, working, absent or invalid memory".into());
        }
        // Inspect the actual memory class, not the planner's rung label: a mislabeled
        // weights order must never bypass the active-worker protection.
        let idle_cache=e.cls==CLASS_KV_IDLE ||
            (e.cls==CLASS_SLACK && (e.slack==SLACK_KV_CHUNKS || e.slack==SLACK_STATE_SLOTS));
        if item.rung>=8 || ((g.id==demander || g.in_flight>0) && !idle_cache) {
            return Err("park violates active-worker or demander protections".into());
        }
        let bytes=taken.entry((item.engine,item.extent)).or_default();
        *bytes=bytes.checked_add(item.bytes).ok_or("park byte count overflow")?;
        if *bytes>e.vram_bytes {return Err("park exceeds the extent's reported memory".into());}
    }
    Ok(())
}

/// The ladder for `need` bytes of VRAM for engine `demander` (policy.h plan_vram).
pub fn plan_vram(need: i64, demander: i32, engines: &[EngineView], c: &Calib, p: &Params, now: u64, allow_stop: bool) -> Plan {
    let mut b = Builder { plan: Plan { need, ..Default::default() }, remaining: need, taken: BTreeMap::new() };
    if need <= 0 {
        return b.plan;
    }
    macro_rules! largest {
        ($r:expr, $eo:expr, $xo:expr) => {
            if b.remaining > 0 {
                let cs = gather(engines, &b, $r, $eo, demander, $xo);
                rung_largest(&mut b, cs);
            }
        };
    }
    macro_rules! lru {
        ($r:expr, $eo:expr, $xo:expr) => {
            if b.remaining > 0 {
                let cs = gather(engines, &b, $r, $eo, demander, $xo);
                rung_lru(&mut b, cs);
            }
        };
    }
    largest!(0, is_other, any_slack);
    largest!(1, is_demander_or_active, pool_slack);
    lru!(2, is_other, kv_idle);
    lru!(3, is_demander, kv_idle);
    lru!(4, is_active_other, kv_idle);
    largest!(5, is_other, cond);
    for (r, xo) in [(6u8, clean_weights as fn(&Extent) -> bool), (7u8, dirty_weights)] {
        if b.remaining > 0 {
            let cs = gather(engines, &b, r, is_other, demander, xo);
            rung_weights(&mut b, cs, c, p, now);
        }
    }
    if b.remaining > 0 && allow_stop {
        let mut idle: Vec<&EngineView> = engines.iter().filter(|g| is_other(g, demander) && !g.exit_protected).collect();
        idle.sort_by(|x, y| x.last_active_ns.cmp(&y.last_active_ns).then(x.id.cmp(&y.id)));
        for g in idle {
            if b.remaining <= 0 {
                break;
            }
            let planned: i64 = b.plan.items.iter().filter(|it| it.engine == g.id).map(|it| it.bytes).sum();
            let more = (g.committed - planned).max(0);
            b.plan.stop.push(g.id);
            b.plan.freed += more;
            b.remaining -= more;
        }
    }
    b.plan.shortfall = b.remaining.max(0);
    b.plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_http_request_allows_idle_parking_but_never_worker_exit() {
        let e=Extent { id:1, cls:CLASS_WEIGHTS, state:STATE_RESIDENT, vram_bytes:4<<30,
            clean:true, source:SOURCE_LAYOUT_CACHE, weight:WEIGHT_LAYER, ..Default::default() };
        let mut worker=EngineView { id:1, committed:20<<30, exit_protected:true,
            extents:vec![e], ..Default::default() };
        let plan=plan_vram(8<<30,0,&[worker.clone()],&Calib::default(),&Params::default(),100_000_000_000,true);
        assert!(!plan.items.is_empty());
        assert!(plan.stop.is_empty());
        assert_eq!(plan.shortfall,4<<30);
        assert!(serde_json::to_value(&worker).unwrap().get("exit_protected").is_none(),"manager-local guard must not change the worker contract");
        worker.exit_protected=false;
        assert_eq!(plan_vram(8<<30,0,&[worker],&Calib::default(),&Params::default(),100_000_000_000,true).stop,vec![1]);
    }

    #[test]
    fn inactive_memory_waiters_still_cannot_park_pinned_working_or_absent_extents() {
        for state in [STATE_RESIDENT,1,2] { for pins in [0,1,3] { for cls in [CLASS_WEIGHTS,CLASS_WORKING] {
            let extent=Extent { id:1, cls, state, pins, vram_bytes:4<<30,clean:true,source:SOURCE_LAYOUT_CACHE,weight:WEIGHT_LAYER,..Default::default() };
            let eligible=state==STATE_RESIDENT && pins==0 && cls!=CLASS_WORKING;
            let g=EngineView {id:1,claim_queued:true,exit_protected:true,committed:4<<30,extents:vec![extent],..Default::default()};
            let plan=plan_vram(1<<30,0,&[g],&Calib::default(),&Params::default(),100_000_000_000,true);
            assert_eq!(!plan.items.is_empty(),eligible,"state={state} pins={pins} class={cls}");
            assert!(plan.stop.is_empty());
        }}}
    }

    #[test]
    fn production_gate_rejects_corrupt_plans_before_any_order() {
        let g=EngineView {id:1,committed:20<<30,extents:vec![Extent{id:5,cls:CLASS_WEIGHTS,state:STATE_RESIDENT,vram_bytes:4<<30,clean:true,source:SOURCE_LAYOUT_CACHE,weight:WEIGHT_LAYER,..Default::default()}],..Default::default()};
        let valid=plan_vram(1<<30,0,&[g.clone()],&Calib::default(),&Params::default(),100_000_000_000,true);
        assert!(!valid.items.is_empty());assert!(validate_vram_plan(&valid,0,&[g.clone()]).is_ok());
        let mut p=valid.clone();p.items[0].bytes=5<<30;assert!(validate_vram_plan(&p,0,&[g.clone()]).is_err());
        let mut p=valid.clone();p.items.push(p.items[0].clone());p.items[0].bytes=4<<30;assert!(validate_vram_plan(&p,0,&[g.clone()]).is_err());
        let mut p=valid.clone();p.items[0].extent=999;assert!(validate_vram_plan(&p,0,&[g.clone()]).is_err());
        let mut pinned=g.clone();pinned.extents[0].pins=1;assert!(validate_vram_plan(&valid,0,&[pinned]).is_err());
        let mut busy=g.clone();busy.in_flight=1;assert!(validate_vram_plan(&valid,0,&[busy.clone()]).is_err());
        let mut mislabeled=valid.clone();mislabeled.items[0].rung=1;
        assert!(validate_vram_plan(&mislabeled,0,&[busy]).is_err(),"rung label must not authorize parking active weights");
        let mut protected=g.clone();protected.exit_protected=true;
        let stop=Plan {stop:vec![1],..Default::default()};assert!(validate_vram_plan(&stop,0,&[protected]).is_err());
        assert!(validate_vram_plan(&stop,1,&[g]).is_err());
    }

    #[derive(Deserialize)]
    struct Vector {
        need: i64,
        demander: i32,
        now: u64,
        allow_stop: bool,
        calib: Calib,
        params: Params,
        engines: Vec<EngineView>,
        plan: Plan,
    }

    /// Every frozen vector (tests/data/policy/vram_vectors.json) gives the same plan here.
    #[test]
    fn policy_matches_the_engines_ladder_on_the_shared_vectors() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/policy/vram_vectors.json");
        let t = std::fs::read_to_string(path).expect("tests/data/policy/vram_vectors.json");
        let vs: Vec<Vector> = serde_json::from_str(&t).unwrap();
        assert!(vs.len() >= 200, "{} vectors", vs.len());
        let mut nonempty = 0;
        for (k, v) in vs.iter().enumerate() {
            let got = plan_vram(v.need, v.demander, &v.engines, &v.calib, &v.params, v.now, v.allow_stop);
            assert_eq!(got, v.plan, "vector {k}");
            nonempty += (!got.items.is_empty() || !got.stop.is_empty()) as usize;
        }
        assert!(nonempty > vs.len() / 2);
    }

    #[test]
    fn policy_rungs_in_ladder_order_on_a_small_fleet() {
        let ext = |id, cls, bytes, last| Extent { id, cls, state: STATE_RESIDENT, vram_bytes: bytes, last_use_ns: last, clean: true, source: SOURCE_LAYOUT_CACHE, ..Default::default() };
        let swift = EngineView { id: 1, model: "swift".into(), last_active_ns: 1, committed: 10 << 30,
            extents: vec![ext(1, CLASS_KV_IDLE, 1 << 30, 5), ext(2, CLASS_WEIGHTS, 4 << 30, 0)], ..Default::default() };
        let kroma = EngineView { id: 2, model: "kroma".into(), ..Default::default() };
        let p = plan_vram(3 << 30, 2, &[swift, kroma], &Calib::default(), &Params::default(), 100_000_000_000, true);
        assert_eq!(p.items.iter().map(|i| RUNG_NAMES[i.rung as usize]).collect::<Vec<_>>(), ["1a", "3a"]);
        assert_eq!(p.shortfall, 0);
    }

    /// The ladder's order over random fleets, and invariant I5 (docs/MEMORY_PRESSURE.md §1: no
    /// weight extent of any model is planned while any parkable idle KV extent is left). Ported
    /// from the engines' C++ ladder test when that ladder was deleted (board retirement): the
    /// manager is the only planner, so the property is tested here, on the planner that runs.
    #[test]
    fn random_fleets_keep_the_ladder_order_and_i5() {
        const KIB: i64 = 1024;
        const MIB: i64 = 1024 * KIB;
        const GIB: i64 = 1024 * MIB;
        const S: u64 = 1_000_000_000;
        // xorshift64*: deterministic, no dependency.
        let mut x: u64 = 0x9E3779B97F4A7C15;
        let mut pick = move |lo: i64, hi: i64| -> i64 {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            lo + (x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as i64 % (hi - lo + 1)
        };
        let base = |id: u64, cls: u8, bytes: i64| Extent { id, cls, state: STATE_RESIDENT, vram_bytes: bytes, ..Default::default() };
        let now: u64 = 1_000_000 * S;
        let (mut plans, mut weight_plans, mut i1_checks) = (0, 0, 0);
        for _round in 0..3000 {
            let n = pick(1, 4) as i32;
            let mut fleet: Vec<EngineView> = Vec::new();
            let mut id = 1u64;
            for g in 0..n {
                let mut e = EngineView { id: g + 1, ..Default::default() };
                e.in_flight = if pick(0, 3) == 0 { pick(1, 4) as i32 } else { 0 };
                e.claim_queued = pick(0, 5) == 0;
                e.exit_protected = pick(0, 3) == 0;
                e.last_active_ns = now - pick(0, 5000) as u64 * S;
                for _ in 0..pick(0, 6) {
                    let mut k = base(id, CLASS_KV_IDLE, pick(1, 200) * MIB);
                    k.owner_sub = pick(1, 3) as u64;
                    k.last_use_ns = now - pick(0, 9000) as u64 * S;
                    k.depth = pick(0, 3) as u32;
                    k.unit = if pick(0, 1) == 1 { 512 * KIB } else { 0 };
                    k.source = SOURCE_HOST_STORE;
                    e.extents.push(k);
                    id += 1;
                }
                for _ in 0..pick(0, 3) {
                    let mut sl = base(id, CLASS_SLACK, pick(1, 500) * MIB);
                    sl.slack = pick(1, 5) as u8;
                    e.extents.push(sl);
                    id += 1;
                }
                for k in 0..pick(0, 12) {
                    let clean = pick(0, 4) != 0;
                    let mut l = base(id, CLASS_WEIGHTS, pick(50, 300) * MIB);
                    l.owner_sub = k as u64;
                    l.weight = WEIGHT_LAYER;
                    l.clean = clean;
                    l.source = if clean { SOURCE_LAYOUT_CACHE } else { SOURCE_HOST_STORE };
                    if pick(0, 6) == 0 {
                        l.pins = 1;
                    }
                    if pick(0, 8) == 0 {
                        l.last_restore_ns = now - pick(0, 4) as u64 * S;
                    }
                    e.extents.push(l);
                    id += 1;
                }
                if pick(0, 3) == 0 {
                    e.extents.push(base(id, CLASS_COND, pick(100, 2000) * MIB));
                    id += 1;
                }
                if pick(0, 4) == 0 {
                    let cached = pick(0, 1) == 1;
                    let mut d = base(id, CLASS_WEIGHTS, pick(500, 6000) * MIB);
                    d.weight = WEIGHT_LORA_DELTA;
                    d.clean = cached;
                    d.source = if cached { SOURCE_LAYOUT_CACHE } else { SOURCE_REBUILD };
                    e.extents.push(d);
                    id += 1;
                }
                e.committed = pick(1, 20) * GIB;
                fleet.push(e);
            }
            let demander = pick(1, n as i64 + 1) as i32; // n + 1: a demander not yet in the fleet
            let need = pick(1, 30000) * MIB;
            let p = plan_vram(need, demander, &fleet, &Calib::default(), &Params::default(), now, true);
            validate_vram_plan(&p,demander,&fleet).expect("generated plan must pass production safety gate");
            plans += 1;
            let mut took: BTreeMap<(i32, u64), i64> = BTreeMap::new();
            let mut last = 0u8;
            let mut saw_weights = false;
            for it in &p.items {
                assert!(it.rung >= last, "rungs in order: {:?}", p.items);
                last = it.rung;
                *took.entry((it.engine, it.extent)).or_default() += it.bytes;
                let g = fleet.iter().find(|g| g.id == it.engine).expect("an engine of the fleet");
                // I1: of an engine with a request in flight only its free pool memory (0b) and,
                // last, its idle KV (1c); of the demander only its own slack and idle KV.
                if g.in_flight > 0 && g.id != demander {
                    assert!(it.rung == 1 || it.rung == 4, "an active engine gave on rung {}", RUNG_NAMES[it.rung as usize]);
                    i1_checks += 1;
                }
                if g.id == demander {
                    assert!(it.rung == 1 || it.rung == 3, "the demander gave on rung {}", RUNG_NAMES[it.rung as usize]);
                }
                saw_weights |= it.cls == CLASS_WEIGHTS;
            }
            let mut sum = 0i64;
            for ((gid, eid), b) in &took {
                let e = fleet.iter().find(|g| g.id == *gid).unwrap().extents.iter().find(|e| e.id == *eid).expect("an extent of that engine");
                assert!(*b <= e.vram_bytes, "more than there is");
                assert!(e.parkable(), "a pinned or absent extent was planned");
                sum += b;
            }
            assert_eq!(sum, p.items.iter().map(|i| i.bytes).sum::<i64>());
            // I5: weights are planned only when every parkable idle KV extent of every engine is taken whole.
            if saw_weights {
                weight_plans += 1;
                for g in &fleet {
                    for e in g.extents.iter().filter(|e| e.cls == CLASS_KV_IDLE && e.parkable()) {
                        assert_eq!(took.get(&(g.id, e.id)).copied().unwrap_or(0), e.vram_bytes,
                                   "I5: layers were planned with idle KV left (engine {}, extent {})", g.id, e.id);
                    }
                }
            }
            for id in &p.stop {
                assert!(!fleet.iter().find(|g|g.id==*id).unwrap().exit_protected,"worker with pending HTTP requests was stopped");
            }
            // Accounting: what is freed covers the need, or the shortfall says by how much not.
            if p.shortfall == 0 {
                assert!(p.freed >= need);
            } else {
                assert_eq!(p.freed + p.shortfall, need);
            }
            if p.stop.is_empty() {
                assert_eq!(p.freed, sum);
            }
        }
        assert_eq!(plans, 3000);
        assert!(weight_plans > 30, "{weight_plans} plans reached the layers");
        assert!(i1_checks > 30, "{i1_checks} items of active engines");
    }

    /// Ported from the engine's pressure test (the engine holds no threshold any more): every
    /// boundary of the level the manager tells its workers.
    #[test]
    fn pressure_levels_at_every_boundary() {
        const G: i64 = 1 << 30;
        const M: i64 = 1 << 20;
        // A 32 GiB card, reserve 256 MiB, floor 512 MiB, 3%: W = max(512 MiB, 0.96 GiB) = 0.96 GiB.
        let w = (0.03 * (32 * G) as f64) as i64;
        let lvl = |free: i64, claims: i64, claim: bool, short: bool| pressure_level(32 * G, free, 256 * M, claims, 512 * M, 0.03, claim, short);
        assert_eq!(lvl(256 * M + w, 0, false, false), "none");        // H == W
        assert_eq!(lvl(256 * M + w - 1, 0, false, false), "low");     // H just under W
        assert_eq!(lvl(256 * M, 0, false, false), "low");             // H == 0
        assert_eq!(lvl(256 * M - 1, 0, false, false), "high");        // H < 0
        assert_eq!(lvl(8 * G, 0, true, false), "low");                // a claim that fits
        assert_eq!(lvl(8 * G, 8 * G, false, false), "high");          // grants not yet committed take the headroom
        assert_eq!(lvl(8 * G, 0, true, true), "critical");            // a claim past its rounds and short
        // The floor rules a small card: 4 GiB x 3% = 123 MiB, so W is the 512 MiB floor.
        assert_eq!(pressure_level(4 * G, 256 * M + 512 * M, 256 * M, 0, 512 * M, 0.03, false, false), "none");
        assert_eq!(pressure_level(4 * G, 256 * M + 512 * M - 1, 256 * M, 0, 512 * M, 0.03, false, false), "low");
    }
}
