//! A worker's options as the worker itself will resolve them (docs/MANAGER.md §3): the engine is
//! run with the manager's command line and `--print-config`, and its table is read. The manager
//! never re-implements the engine's option rules.

use crate::protocol::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Default)]
pub struct Resolved {
    /// flag -> value, as --print-config shows them.
    pub rows: BTreeMap<String, String>,
    /// Every row that decides what the worker runs: the restart test of a reload.
    pub fingerprint: String,
    /// max-queued-requests + max-waiting-requests: the engine's own bound.
    pub limit: usize,
}

/// Rows the manager writes per start, which never make a worker's options differ.
const NOT_FINGERPRINTED: &[&str] = &[
    FLAG_PORT,
    FLAG_HOST,
    FLAG_CONFIG,
    FLAG_PRINT_CONFIG,
    FLAG_HOT_CACHE,
    FLAG_ADOPT_CHUNKS,
    FLAG_CHUNK_MIB,
    "--no-config",
];

/// The leading whole number of a shown value ("4096 MiB" -> 4096).
pub fn leading_int(v: &str) -> Option<i64> {
    let t: String = v.trim().chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
    t.parse().ok()
}

pub fn parse_print_config(text: &str) -> Result<Resolved, String> {
    let mut rows = BTreeMap::new();
    // Options set by the settings file or the command line: the fingerprint's. A default is left
    // out, so a rebuild that adds options (or shows a default differently) never restarts a worker
    // on a reload; a new build reaches workers by a rolling restart.
    let mut set = std::collections::BTreeSet::new();
    for line in text.lines() {
        // "%-34s %-48s [%s]": flag, value (may hold spaces), source in brackets at the end.
        let Some(flag_end) = line.find(' ') else { continue };
        let flag = &line[..flag_end];
        if !flag.starts_with('-') {
            continue;
        }
        // The source is the bracketed group that ends the line, which may hold brackets itself
        // ("[radiance.conf [model:x]]"): match it from the end.
        let b = line.trim_end().as_bytes();
        if b.last() != Some(&b']') {
            continue;
        }
        let mut depth = 0i32;
        let mut open = None;
        for k in (0..b.len()).rev() {
            match b[k] {
                b']' => depth += 1,
                b'[' => {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(k);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(open) = open else { continue };
        if open < flag_end {
            continue;
        }
        let value = line[flag_end..open].trim();
        let source = line[open + 1..b.len() - 1].trim();
        rows.insert(flag.to_string(), value.to_string());
        if source != "default" {
            set.insert(flag.to_string());
        }
    }
    if rows.is_empty() {
        return Err("the engine printed no configuration".into());
    }
    let mut fingerprint = String::new();
    for (k, v) in &rows {
        if set.contains(k) && !NOT_FINGERPRINTED.contains(&k.as_str()) {
            fingerprint += &format!("{k}={v}\n");
        }
    }
    let seqs = rows.get("--max-num-seqs").and_then(|v| leading_int(v)).unwrap_or(256);
    let queued = match rows.get("--max-queued-requests") {
        Some(v) if v.starts_with("auto") => 8 * seqs,
        Some(v) => leading_int(v).unwrap_or(8 * seqs),
        None => 8 * seqs,
    };
    let waiting = rows.get("--max-waiting-requests").and_then(|v| leading_int(v)).unwrap_or(0);
    Ok(Resolved { rows, fingerprint, limit: (queued + waiting).max(1) as usize })
}

impl Resolved {
    pub fn get(&self, flag: &str) -> Option<&str> {
        self.rows.get(flag).map(String::as_str)
    }
    pub fn kv_save_dir(&self) -> Option<PathBuf> {
        self.get("--mem-kv-save-dir").filter(|v| v.starts_with('/')).map(PathBuf::from)
    }
}

/// The worker command line's manager-owned part, without the descriptors.
pub fn base_args(config: &Path, name: &str, port: u16) -> Vec<String> {
    vec![
        FLAG_CONFIG.into(),
        config.to_string_lossy().into_owned(),
        FLAG_SERVED.into(),
        name.into(),
        FLAG_HOST.into(),
        "127.0.0.1".into(),
        FLAG_PORT.into(),
        port.to_string(),
    ]
}

/// Runs `<binary> <base args> --print-config` (fast: before any model or device work).
pub fn resolve(binary: &Path, config: &Path, name: &str) -> Result<Resolved, String> {
    let out = Command::new(binary)
        .args(base_args(config, name, 0))
        .arg(FLAG_PRINT_CONFIG)
        .output()
        .map_err(|e| format!("{}: {e}", binary.display()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let first: Vec<&str> = err.lines().filter(|l| !l.trim().is_empty()).take(3).collect();
        return Err(format!("[model:{name}] does not resolve: {}", first.join(" / ")));
    }
    parse_print_config(&String::from_utf8_lossy(&out.stdout))
}

/// The handshake (core/manager_protocol.h): the worker build's protocol version.
pub fn protocol_version(binary: &Path) -> Result<u32, String> {
    let out = Command::new(binary)
        .arg(FLAG_PROTOCOL)
        .output()
        .map_err(|e| format!("{}: {e}", binary.display()))?;
    let s = String::from_utf8_lossy(&out.stdout);
    match (out.status.success(), s.trim().parse::<u32>()) {
        (true, Ok(v)) => Ok(v),
        _ => Err(format!(
            "{} does not answer {FLAG_PROTOCOL} (a build older than the manager protocol): rebuild build/",
            binary.display()
        )),
    }
}

/// Checks the handshake: Ok, or the refusal every start reports.
pub fn check_protocol(binary: &Path) -> Result<(), String> {
    let v = protocol_version(binary)?;
    if v != PROTOCOL_VERSION {
        return Err(format!(
            "{} speaks manager protocol {v}, this manager {PROTOCOL_VERSION}: rebuild both from one tree (ninja -C build)",
            binary.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
--model                            /opt/radiance/models/x.rad                       [radiance.conf [model:radiance-swift]]
--config                           /opt/radiance/radiance.conf                      [command line]
--host                             127.0.0.1                                        [command line]
--port                             0                                                [command line]
--max-num-seqs                     12                                               [radiance.conf [model:radiance-swift]]
--max-queued-requests              24                                               [radiance.conf [model:radiance-swift]]
--max-waiting-requests             32                                               [radiance.conf [global]]
--mem-host-reserve-mib             4096 MiB                                         [radiance.conf [global]]
--mem-kv-save-dir                  /dev/shm/radiance-mem/kv [x]                     [radiance.conf [global]]
--max-model-len                    0 (the model's training context)                 [default]
--mem-kv-adopt-chunks               4                                                [command line]
";

    #[test]
    fn resolve_reads_the_engines_table_and_its_limit() {
        let r = parse_print_config(SAMPLE).unwrap();
        assert_eq!(r.limit, 56);
        assert_eq!(r.get("--max-model-len"), Some("0 (the model's training context)"));
        assert_eq!(r.kv_save_dir().unwrap(), PathBuf::from("/dev/shm/radiance-mem/kv [x]"));
        assert!(r.fingerprint.contains("--max-num-seqs=12"));
        assert!(!r.fingerprint.contains("--port") && !r.fingerprint.contains("--mem-kv-adopt-chunks"));
        // Only the worker's own options change the fingerprint.
        let moved = parse_print_config(&SAMPLE.replace("--port                             0", "--port                             9")).unwrap();
        assert_eq!(moved.fingerprint, r.fingerprint);
        let changed = parse_print_config(&SAMPLE.replace("24      ", "25      ")).unwrap();
        assert_ne!(changed.fingerprint, r.fingerprint);
        assert_eq!(changed.limit, 57);
        // A newer build's new option at its default, or a default shown differently: no restart.
        let newer = parse_print_config(&(SAMPLE.to_string()
            + "--mem-new-thing                    7                                                [default]\n"))
            .unwrap();
        assert_eq!(newer.fingerprint, r.fingerprint);
        let shown = parse_print_config(&SAMPLE.replace("0 (the model's training context)", "0 (training context)")).unwrap();
        assert_eq!(shown.fingerprint, r.fingerprint);
    }

    #[test]
    fn resolve_auto_queue_is_eight_per_sequence() {
        let t = SAMPLE.replace("24                                               [radiance.conf [model:radiance-swift]]",
                               "auto (8 x --max-num-seqs)                        [default]");
        assert_eq!(parse_print_config(&t).unwrap().limit, 8 * 12 + 32);
        assert!(parse_print_config("garbage").is_err());
        assert_eq!(leading_int("4096 MiB"), Some(4096));
    }
}
