//! The manager-worker contract, mirrored by hand from `core/manager_protocol.h`
//! (docs/MANAGER.md §2.1). The test below parses that header and fails on any difference, so a
//! change on either side without the other breaks `cargo test`.

pub const PROTOCOL_VERSION: u32 = 19;

pub const FLAG_CONFIG: &str = "--config";
pub const FLAG_SERVED: &str = "--served-model-name";
pub const FLAG_HOST: &str = "--host";
pub const FLAG_PORT: &str = "--port";
pub const FLAG_HOT_CACHE: &str = "--mem-kv-hot-cache";
pub const FLAG_ADOPT_CHUNKS: &str = "--mem-kv-adopt-chunks";
pub const FLAG_CHUNK_MIB: &str = "--mem-kv-chunk-mib";
/// On every worker: it was started by the manager, and descriptor FD_CONTROL is the control socket.
pub const FLAG_MANAGER_LINK: &str = "--manager-link";
/// On every worker: the VRAM it leaves unclaimed when it sizes itself (mem-vram-reserve-mib).
pub const FLAG_VRAM_RESERVE: &str = "--vram-reserve-mib";
pub const FLAG_PRINT_CONFIG: &str = "--print-config";
pub const FLAG_PROTOCOL: &str = "--protocol-version";

/// The last save's chunks are inherited from this descriptor on.
pub const FD_CHUNK0: i32 = 10;
/// The control socket (core/manager_protocol.h): ASK/ALIVE with ids and purposes, RECLAIM/RECLAIMED.
pub const FD_CONTROL: i32 = 5;
pub const ASK: &str = "ASK";
pub const ALIVE: &str = "ALIVE";
pub const RECLAIM: &str = "RECLAIM";
pub const RECLAIMED: &str = "RECLAIMED";
pub const CLAIM: &str = "CLAIM";
pub const CLAIM_REQUEST: &str = "CLAIM_REQUEST";
pub const GRANT: &str = "GRANT";
pub const REFUSE: &str = "REFUSE";
pub const DONE: &str = "DONE";
pub const GIVE: &str = "GIVE";
pub const FILLED: &str = "FILLED";
pub const UNMAPPED: &str = "UNMAPPED";
/// manager -> worker: "PRESSURE vram <none|low|high|critical>".
pub const PRESSURE: &str = "PRESSURE";
pub const PURPOSE_KV: &str = "kv";
pub const PURPOSE_LAYERS: &str = "layers";
pub const HOST_CLAIM: &str = "HOST_CLAIM";
pub const HOST_DONE: &str = "HOST_DONE";
pub const PURPOSE_STORE: &str = "store";
pub const MAX_CHUNKS: usize = 250;
pub const MAX_VRAM_BLOCKS: usize = 500;

pub const EVENT: &str = "EVENT";
pub const EVENT_EXTENTS: &str = "extents";

pub const EXPERIMENT_SCHEMA: u32 = 3;
pub const ROUTE_IMAGE_EXPERIMENT: &str = "/admin/experiments/image";
pub const ROUTE_HEALTH: &str = "/health";
/// The workers' memory routes the arbiter calls (loopback, never proxied).
pub const ROUTE_MEM: &str = "/admin/mem";
pub const ROUTE_MEM_PARK: &str = "/admin/mem/park";
pub const ROUTE_MEM_EXIT: &str = "/admin/mem/exit";
pub const MEM_SCHEMA: u32 = 2;
pub const ITEM_SLACK: &str = "slack";
pub const ITEM_STATE_SLOTS: &str = "state_slots";
pub const ITEM_KV_IDLE: &str = "kv_idle";
pub const ITEM_ARENA: &str = "arena";
pub const ITEM_COND: &str = "cond";
pub const ITEM_WEIGHTS_TAIL: &str = "weights_tail";
pub const REASON_STALE_EPOCH: &str = "stale_epoch";
pub const REASON_ACTIVE: &str = "active";
pub const REASON_EXITING: &str = "exiting";
pub const REASON_NO_MANAGER: &str = "no_manager";
pub const CLASS_NAMES: &str = "slack,kv_idle,cond,weights,working";
pub const SOURCE_NAMES: &str = "None,HostStore,SpillFile,LayoutCache,Container,Rebuild";
pub const STATE_RESIDENT: &str = "resident";
/// A worker whose port was taken exits with this status (not a log line to look for).
pub const EXIT_CANNOT_BIND: i32 = 98;
pub const ROUTE_ADMIN_PREFIX: &str = "/admin/";

pub const KVSAVE_MAGIC: &[u8; 8] = b"RADKVSAV";
pub const KVSAVE_VERSION: u32 = 1;
pub const KVSAVE_HEADER_BYTES: usize = 4096;
pub const KVSAVE_OFF_VERSION: usize = 8;
pub const KVSAVE_OFF_HEADER_BYTES: usize = 12;
pub const KVSAVE_OFF_CREATED_NS: usize = 16;
pub const KVSAVE_OFF_PID: usize = 24;
pub const KVSAVE_OFF_SERVED: usize = 32;
pub const KVSAVE_LEN_SERVED: usize = 256;
pub const KVSAVE_OFF_BLOCK_TOKENS: usize = 432;
pub const KVSAVE_OFF_N_ENTRIES: usize = 448;
pub const KVSAVE_OFF_N_SNAPS: usize = 456;
pub const KVSAVE_OFF_INDEX_OFF: usize = 464;
pub const KVSAVE_OFF_INDEX_BYTES: usize = 472;
pub const KVSAVE_OFF_DATA_BYTES: usize = 488;
pub const KVSAVE_OFF_HEADER_SUM: usize = 4088;
pub const KVSAVE_SUM_VECTOR_1000: u64 = 0x18dc_f0b5_a2d6_0e05;
pub const KVSAVE_SUM_VECTOR_0: u64 = 0xeffa_3501_7849_ae85;
pub const KVSAVE_SUM_VECTOR_37: u64 = 0xc92c_6a20_dd97_f670;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn header() -> HashMap<String, String> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../core/manager_protocol.h");
        let text = std::fs::read_to_string(path).expect("core/manager_protocol.h");
        let mut out = HashMap::new();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            if it.next() != Some("#define") {
                continue;
            }
            let (Some(name), Some(value)) = (it.next(), it.next()) else { continue };
            out.insert(name.to_string(), value.to_string());
        }
        out
    }

    fn num(v: &str) -> u64 {
        let v = v.trim_end_matches("ull").trim_end_matches("u");
        match v.strip_prefix("0x") {
            Some(h) => u64::from_str_radix(h, 16).unwrap(),
            None => v.parse().unwrap(),
        }
    }

    #[test]
    fn protocol_mirror_matches_core_manager_protocol_h() {
        let h = header();
        let strs: &[(&str, &str)] = &[
            ("RAD_MANAGER_FLAG_CONFIG", FLAG_CONFIG),
            ("RAD_MANAGER_FLAG_SERVED", FLAG_SERVED),
            ("RAD_MANAGER_FLAG_HOST", FLAG_HOST),
            ("RAD_MANAGER_FLAG_PORT", FLAG_PORT),
            ("RAD_MANAGER_FLAG_HOT_CACHE", FLAG_HOT_CACHE),
            ("RAD_MANAGER_FLAG_ADOPT_CHUNKS", FLAG_ADOPT_CHUNKS),
            ("RAD_MANAGER_FLAG_CHUNK_MIB", FLAG_CHUNK_MIB),
            ("RAD_MANAGER_FLAG_MANAGER_LINK", FLAG_MANAGER_LINK),
            ("RAD_MANAGER_FLAG_VRAM_RESERVE", FLAG_VRAM_RESERVE),
            ("RAD_MANAGER_FLAG_PRINT_CONFIG", FLAG_PRINT_CONFIG),
            ("RAD_MANAGER_FLAG_PROTOCOL", FLAG_PROTOCOL),
            ("RAD_MANAGER_ROUTE_IMAGE_EXPERIMENT", ROUTE_IMAGE_EXPERIMENT),
            ("RAD_MANAGER_ROUTE_HEALTH", ROUTE_HEALTH),
            ("RAD_MANAGER_ROUTE_ADMIN_PREFIX", ROUTE_ADMIN_PREFIX),
            ("RAD_MANAGER_ASK", ASK),
            ("RAD_MANAGER_ALIVE", ALIVE),
            ("RAD_MANAGER_RECLAIM", RECLAIM),
            ("RAD_MANAGER_RECLAIMED", RECLAIMED),
            ("RAD_MANAGER_CLAIM", CLAIM),
            ("RAD_MANAGER_CLAIM_REQUEST", CLAIM_REQUEST),
            ("RAD_MANAGER_GRANT", GRANT),
            ("RAD_MANAGER_REFUSE", REFUSE),
            ("RAD_MANAGER_DONE", DONE),
            ("RAD_MANAGER_GIVE", GIVE),
            ("RAD_MANAGER_FILLED", FILLED),
            ("RAD_MANAGER_UNMAPPED", UNMAPPED),
            ("RAD_MANAGER_PRESSURE", PRESSURE),
            ("RAD_MANAGER_EVENT", EVENT),
            ("RAD_MANAGER_EVENT_EXTENTS", EVENT_EXTENTS),
            ("RAD_MANAGER_ROUTE_MEM", ROUTE_MEM),
            ("RAD_MANAGER_ROUTE_MEM_PARK", ROUTE_MEM_PARK),
            ("RAD_MANAGER_ROUTE_MEM_EXIT", ROUTE_MEM_EXIT),
            ("RAD_MANAGER_ITEM_SLACK", ITEM_SLACK),
            ("RAD_MANAGER_ITEM_STATE_SLOTS", ITEM_STATE_SLOTS),
            ("RAD_MANAGER_ITEM_KV_IDLE", ITEM_KV_IDLE),
            ("RAD_MANAGER_ITEM_ARENA", ITEM_ARENA),
            ("RAD_MANAGER_ITEM_COND", ITEM_COND),
            ("RAD_MANAGER_ITEM_WEIGHTS_TAIL", ITEM_WEIGHTS_TAIL),
            ("RAD_MANAGER_REASON_STALE_EPOCH", REASON_STALE_EPOCH),
            ("RAD_MANAGER_REASON_ACTIVE", REASON_ACTIVE),
            ("RAD_MANAGER_REASON_EXITING", REASON_EXITING),
            ("RAD_MANAGER_REASON_NO_MANAGER", REASON_NO_MANAGER),
            ("RAD_MANAGER_CLASS_NAMES", CLASS_NAMES),
            ("RAD_MANAGER_SOURCE_NAMES", SOURCE_NAMES),
            ("RAD_MANAGER_STATE_RESIDENT", STATE_RESIDENT),
            ("RAD_MANAGER_PURPOSE_KV", PURPOSE_KV),
            ("RAD_MANAGER_PURPOSE_LAYERS", PURPOSE_LAYERS),
            ("RAD_MANAGER_HOST_CLAIM", HOST_CLAIM),
            ("RAD_MANAGER_HOST_DONE", HOST_DONE),
            ("RAD_MANAGER_PURPOSE_STORE", PURPOSE_STORE),
            ("RAD_KVSAVE_MAGIC", std::str::from_utf8(KVSAVE_MAGIC).unwrap()),
        ];
        for (name, want) in strs {
            assert_eq!(h.get(*name).map(String::as_str), Some(format!("\"{want}\"").as_str()), "{name}");
        }
        let nums: &[(&str, u64)] = &[
            ("RAD_MANAGER_EXPERIMENT_SCHEMA", EXPERIMENT_SCHEMA as u64),
            ("RAD_MANAGER_PROTOCOL_VERSION", PROTOCOL_VERSION as u64),
            ("RAD_MANAGER_FD_CHUNK0", FD_CHUNK0 as u64),
            ("RAD_MANAGER_FD_CONTROL", FD_CONTROL as u64),
            ("RAD_MANAGER_MAX_CHUNKS", MAX_CHUNKS as u64),
            ("RAD_MANAGER_MAX_VRAM_BLOCKS", MAX_VRAM_BLOCKS as u64),
            ("RAD_MANAGER_MEM_SCHEMA", MEM_SCHEMA as u64),
            ("RAD_MANAGER_EXIT_CANNOT_BIND", EXIT_CANNOT_BIND as u64),
            ("RAD_KVSAVE_VERSION", KVSAVE_VERSION as u64),
            ("RAD_KVSAVE_HEADER_BYTES", KVSAVE_HEADER_BYTES as u64),
            ("RAD_KVSAVE_OFF_VERSION", KVSAVE_OFF_VERSION as u64),
            ("RAD_KVSAVE_OFF_HEADER_BYTES", KVSAVE_OFF_HEADER_BYTES as u64),
            ("RAD_KVSAVE_OFF_CREATED_NS", KVSAVE_OFF_CREATED_NS as u64),
            ("RAD_KVSAVE_OFF_PID", KVSAVE_OFF_PID as u64),
            ("RAD_KVSAVE_OFF_SERVED", KVSAVE_OFF_SERVED as u64),
            ("RAD_KVSAVE_LEN_SERVED", KVSAVE_LEN_SERVED as u64),
            ("RAD_KVSAVE_OFF_BLOCK_TOKENS", KVSAVE_OFF_BLOCK_TOKENS as u64),
            ("RAD_KVSAVE_OFF_N_ENTRIES", KVSAVE_OFF_N_ENTRIES as u64),
            ("RAD_KVSAVE_OFF_N_SNAPS", KVSAVE_OFF_N_SNAPS as u64),
            ("RAD_KVSAVE_OFF_INDEX_OFF", KVSAVE_OFF_INDEX_OFF as u64),
            ("RAD_KVSAVE_OFF_INDEX_BYTES", KVSAVE_OFF_INDEX_BYTES as u64),
            ("RAD_KVSAVE_OFF_DATA_BYTES", KVSAVE_OFF_DATA_BYTES as u64),
            ("RAD_KVSAVE_OFF_HEADER_SUM", KVSAVE_OFF_HEADER_SUM as u64),
            ("RAD_KVSAVE_SUM_VECTOR_1000", KVSAVE_SUM_VECTOR_1000),
            ("RAD_KVSAVE_SUM_VECTOR_0", KVSAVE_SUM_VECTOR_0),
            ("RAD_KVSAVE_SUM_VECTOR_37", KVSAVE_SUM_VECTOR_37),
        ];
        for (name, want) in nums {
            assert_eq!(h.get(*name).map(|v| num(v)), Some(*want), "{name}");
        }
        // Every RAD_ define is mirrored: a new one in the header must be added here too.
        let mirrored: Vec<&str> = strs.iter().map(|x| x.0).chain(nums.iter().map(|x| x.0)).collect();
        for k in h.keys() {
            assert!(mirrored.contains(&k.as_str()), "{k} is in core/manager_protocol.h but not mirrored");
        }
    }
}
