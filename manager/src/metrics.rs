//! GET /metrics: the manager's own state in Prometheus text (docs/MANAGER.md §10, audit C37). The
//! engines keep their own /metrics (reached as /upstream/NAME/metrics); what is here is what only
//! the manager knows: the pool, the VRAM ledger, the claims it arbitrated and the orders it sent,
//! each worker's life cycle, and the card's pressure as it measures it against its thresholds.

use crate::manager::Manager;
use serde_json::Value;
use std::fmt::Write;

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

struct Out(String);

impl Out {
    fn head(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.0, "# HELP {name} {help}\n# TYPE {name} {kind}");
    }
    fn line(&mut self, name: &str, labels: &[(&str, &str)], v: f64) {
        let l: Vec<String> = labels.iter().map(|(k, v)| format!("{k}=\"{}\"", esc(v))).collect();
        if l.is_empty() {
            let _ = writeln!(self.0, "{name} {v}");
        } else {
            let _ = writeln!(self.0, "{name}{{{}}} {v}", l.join(","));
        }
    }
}

const STATES: [&str; 4] = ["stopped", "starting", "ready", "stopping"];
const LEVELS: [&str; 4] = ["none", "low", "high", "critical"];
const CLASSES: [(&str, &str); 5] = [("cls0", "slack"), ("cls1", "kv_idle"), ("cls2", "cond"), ("cls3", "weights"), ("cls9", "working")];

pub fn render(m: &Manager) -> String {
    let st = m.status();
    let mg = &st["manager"];
    let f = |v: &Value| v.as_f64().unwrap_or(0.0);
    let mut o = Out(String::new());
    o.head("radiance_manager_up", "gauge", "1 while the manager serves; its worker protocol as a label.");
    o.line("radiance_manager_up", &[("protocol", &mg["protocol"].to_string())], 1.0);

    // The host-RAM pool.
    if let Some(p) = mg["pool"].as_object() {
        o.head("radiance_manager_pool_chunks", "gauge", "The host-RAM pool's chunks by state.");
        for s in ["free_faulted", "free_unfaulted", "held"] {
            o.line("radiance_manager_pool_chunks", &[("state", s)], f(&p[s]));
        }
        o.head("radiance_manager_pool_bytes", "gauge", "The pool's size.");
        o.line("radiance_manager_pool_bytes", &[], f(&p["bytes"]));
        o.head("radiance_manager_pool_chunk_bytes", "gauge", "One chunk's size.");
        o.line("radiance_manager_pool_chunk_bytes", &[], f(&p["chunk_bytes"]));
        o.head("radiance_manager_pool_held_chunks", "gauge", "Chunks held, by owner (a model's saved KV, its layer copies, its host store).");
        for (owner, n) in p["held_by"].as_object().into_iter().flatten() {
            o.line("radiance_manager_pool_held_chunks", &[("owner", owner)], f(n));
        }
        o.head("radiance_manager_pool_grown_chunks_total", "counter", "Chunks the pool grew by.");
        o.line("radiance_manager_pool_grown_chunks_total", &[], f(&p["grown_chunks"]));
        o.head("radiance_manager_pool_shrunk_chunks_total", "counter", "Chunks the pool gave back to the host.");
        o.line("radiance_manager_pool_shrunk_chunks_total", &[], f(&p["shrunk_chunks"]));
        o.head("radiance_manager_pool_refused_total", "counter", "Asks the pool had no room for (a save that went to the directory).");
        o.line("radiance_manager_pool_refused_total", &[], f(&p["refused"]));
    }
    o.head("radiance_manager_hot_cache_bytes", "gauge", "Saved KV of stopped and restarting workers held in the pool.");
    o.line("radiance_manager_hot_cache_bytes", &[], f(&mg["hot_cache_bytes"]));
    o.head("radiance_manager_hot_cache_cap_bytes", "gauge", "hot-cache-cap-mib.");
    o.line("radiance_manager_hot_cache_cap_bytes", &[], f(&mg["hot_cache_cap_bytes"]));

    // The VRAM ledger (phase 3e).
    o.head("radiance_manager_vram_ledger_bytes", "gauge", "VRAM blocks the manager owns: held (mapped by a worker) and idle.");
    o.line("radiance_manager_vram_ledger_bytes", &[("state", "held")], f(&mg["vram_blocks"]["held_bytes"]));
    o.line("radiance_manager_vram_ledger_bytes", &[("state", "idle")], f(&mg["vram_blocks"]["idle_bytes"]));

    // Claims and orders.
    o.head("radiance_manager_claims_total", "counter", "VRAM claims the manager arbitrated, by result.");
    o.line("radiance_manager_claims_total", &[("result", "granted")], f(&mg["arbiter"]["granted"]));
    o.line("radiance_manager_claims_total", &[("result", "refused")], f(&mg["arbiter"]["refused"]));
    o.head("radiance_manager_claims_committing", "gauge", "Grants the card does not show committed yet.");
    o.line("radiance_manager_claims_committing", &[], f(&mg["arbiter"]["committing"]));
    o.head("radiance_manager_claims_arbitrating", "gauge", "Claims being arbitrated now (one plans at a time; the rest queue).");
    o.line("radiance_manager_claims_arbitrating", &[], m.claims_arbitrating.load(std::sync::atomic::Ordering::SeqCst) as f64);
    o.head("radiance_manager_orders_total", "counter", "Orders sent to workers, by kind and result.");
    {
        let ord = m.orders.lock().unwrap();
        for kind in ["park", "exit"] {
            for result in ["ok", "refused", "stale", "unanswered"] {
                o.line("radiance_manager_orders_total", &[("kind", kind), ("result", result)],
                       *ord.get(&(kind.to_string(), result.to_string())).unwrap_or(&0) as f64);
            }
        }
    }
    o.head("radiance_manager_park_freed_bytes_total", "counter", "VRAM the workers reported freeing for park orders.");
    o.line("radiance_manager_park_freed_bytes_total", &[], m.park_freed.load(std::sync::atomic::Ordering::SeqCst) as f64);

    // The card as the manager measures it.
    o.head("rad_mem_pressure_level", "gauge", "VRAM pressure per card as the manager tells its workers: 0 none, 1 low, 2 high, 3 critical.");
    o.head("rad_mem_tier_free_bytes", "gauge", "Free VRAM per card (sysfs).");
    o.head("rad_mem_tier_headroom_bytes", "gauge", "Free VRAM less the reserve and the grants not yet committed.");
    let reserve = m.cfg().manager.int("mem-vram-reserve-mib") << 20;
    for (dev, level) in mg["pressure"].as_object().into_iter().flatten() {
        let lv = LEVELS.iter().position(|l| Some(*l) == level.as_str()).unwrap_or(0);
        o.line("rad_mem_pressure_level", &[("tier", "vram"), ("device", dev)], lv as f64);
        if let Some((_, free)) = crate::arbiter::vram(dev) {
            o.line("rad_mem_tier_free_bytes", &[("tier", "vram"), ("device", dev)], free as f64);
            o.line("rad_mem_tier_headroom_bytes", &[("tier", "vram"), ("device", dev)], (free - reserve - m.committing("", free)) as f64);
        }
    }

    // Each worker.
    o.head("radiance_manager_worker_state", "gauge", "1 for the worker's state.");
    o.head("radiance_manager_worker_starts_total", "counter", "Starts of the worker under this manager.");
    o.head("radiance_manager_worker_in_flight", "gauge", "Requests passed to the worker and not finished.");
    o.head("radiance_manager_worker_held", "gauge", "Requests held ahead of the worker (starting, or yielding its memory).");
    o.head("radiance_manager_worker_yielding", "gauge", "1 while the worker yields for a claim.");
    o.head("radiance_manager_worker_resident_bytes", "gauge", "The worker's resident VRAM by extent class, as it last pushed its extents.");
    o.head("radiance_manager_worker_extents_age_seconds", "gauge", "Age of the worker's last extents event.");
    o.head("radiance_manager_worker_pool_chunks", "gauge", "Pool chunks the worker holds, by purpose.");
    for w in st["workers"].as_array().into_iter().flatten() {
        let name = w["model"].as_str().unwrap_or("");
        let state = w["state"].as_str().unwrap_or("");
        for s in STATES {
            o.line("radiance_manager_worker_state", &[("model", name), ("state", s)], if s == state { 1.0 } else { 0.0 });
        }
        o.line("radiance_manager_worker_starts_total", &[("model", name)], f(&w["starts"]));
        o.line("radiance_manager_worker_in_flight", &[("model", name)], f(&w["in_flight"]));
        o.line("radiance_manager_worker_held", &[("model", name)], f(&w["held"]));
        o.line("radiance_manager_worker_yielding", &[("model", name)], if w["yielding"].is_null() { 0.0 } else { 1.0 });
        if let Some(v) = w["view"].as_object() {
            for (k, cls) in CLASSES {
                o.line("radiance_manager_worker_resident_bytes", &[("model", name), ("class", cls)], f(&v["resident_by_class"][k]));
            }
            o.line("radiance_manager_worker_extents_age_seconds", &[("model", name)], f(&v["age_ms"]) / 1000.0);
        }
        o.line("radiance_manager_worker_pool_chunks", &[("model", name), ("purpose", "kv")], f(&w["hot_cache"]["chunks"]));
        o.line("radiance_manager_worker_pool_chunks", &[("model", name), ("purpose", "layers")], f(&w["layer_copy_chunks"]));
        o.line("radiance_manager_worker_pool_chunks", &[("model", name), ("purpose", "store")], f(&w["store_chunks"]));
    }
    o.0
}
