//! radiance-manager: the one supervising process in front of every radiance engine
//! (docs/MANAGER.md).
//!
//!   radiance-manager [--config PATH] [--check] [--print-config] [--print-defaults]

use radiance_manager::{config, logs::Logs, manager, protocol, resolve, server};
use std::path::PathBuf;
use std::sync::Arc;

fn usage() -> ! {
    eprintln!(
        "usage: radiance-manager [--config PATH] [--check] [--print-config] [--print-defaults] [--version]\n\
         \n  --config PATH     radiance.conf (default: the one two directories above this executable)\n  \
         --check           load the configuration, check the handshake, resolve every worker, exit\n  \
         --print-config    every manager option with its value and source\n  \
         --print-defaults  the [manager] part of radiance.defaults.conf\n"
    );
    std::process::exit(2)
}

fn default_config() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()).map(|p| p.join("radiance.conf")).unwrap_or_default()
}

fn main() {
    let mut conf: Option<PathBuf> = None;
    let (mut check, mut print, mut defaults) = (false, false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--config" => conf = Some(args.next().map(PathBuf::from).unwrap_or_else(|| usage())),
            "--check" => check = true,
            "--print-config" => print = true,
            "--print-defaults" => defaults = true,
            "--version" => {
                println!("radiance-manager {} (manager protocol {})", env!("CARGO_PKG_VERSION"), protocol::PROTOCOL_VERSION);
                return;
            }
            _ => usage(),
        }
    }
    if defaults {
        print!("{}", config::print_defaults());
        return;
    }
    let path = conf.unwrap_or_else(default_config);
    let path = std::fs::canonicalize(&path).unwrap_or(path);
    let cfg = match config::load(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[manager] {e}");
            std::process::exit(1)
        }
    };
    if print {
        print!("{}", config::print_config(&cfg));
        return;
    }
    let (binary, _) = manager::worker_paths(&cfg);
    let proto = resolve::check_protocol(&binary).err();
    let resolved = manager::resolve_all(&binary, &cfg);
    for w in &cfg.warnings {
        eprintln!("[manager] warning: {w}");
    }
    if check {
        let mut bad = proto.is_some();
        if let Some(p) = &proto {
            eprintln!("[manager] {p}");
        }
        for (n, r) in &resolved {
            match r {
                Ok(r) => println!("{n:<24} ok, limit {}", r.limit),
                Err(e) => {
                    bad = true;
                    println!("{n:<24} {e}")
                }
            }
        }
        std::process::exit(if bad { 1 } else { 0 });
    }

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async move {
        let logs = Logs::new(cfg.manager.int("log-ring-lines") as usize);
        let listen = cfg.listen();
        let m = manager::Manager::new(cfg.clone(), logs);
        m.install(cfg, resolved.clone());
        // The hot cache's pool, kept within the engines' own host reserve.
        let reserve_mib = resolved
            .values()
            .filter_map(|r| r.as_ref().ok())
            .filter_map(|r| r.get("--mem-host-reserve-mib").and_then(resolve::leading_int))
            .max()
            .unwrap_or(4096);
        m.start_pool((reserve_mib.max(0) as u64) << 20);
        m.start_pressure();
        if let Some(p) = proto {
            m.log(&format!("handshake failed, no worker will start: {p}"));
            *m.protocol_error.write().unwrap() = Some(p);
        }
        for (n, r) in &resolved {
            if let Err(e) = r {
                m.log(&format!("{n}: {e} (its requests get 503 until a reload fixes it)"));
            }
        }
        let listener = match tokio::net::TcpListener::bind(listen).await {
            Ok(l) => l,
            Err(e) => {
                m.log(&format!("cannot listen on {listen}: {e}"));
                std::process::exit(1)
            }
        };
        m.log(&format!(
            "listening on {listen}: {} models, worker {}, protocol {}",
            m.workers.read().unwrap().len(),
            m.binary.display(),
            protocol::PROTOCOL_VERSION
        ));
        let cfg = m.cfg();
        for e in &cfg.models {
            if e.opts.on("preload") {
                if let Some(w) = m.worker(&e.name) {
                    let mm = m.clone();
                    tokio::spawn(async move {
                        let _ = mm.start_now(&w).await;
                    });
                }
            }
        }
        let srv = tokio::spawn(server::serve(m.clone(), listener));
        let mut hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).unwrap();
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        let mut int = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).unwrap();
        loop {
            tokio::select! {
                _ = hup.recv() => {
                    if let Err(e) = m.reload().await { m.log(&format!("reload refused: {e}")); }
                }
                _ = term.recv() => break,
                _ = int.recv() => break,
            }
        }
        m.log("stopping: every worker saves and exits");
        srv.abort();
        m.shutdown().await;
        m.log("stopped");
    });
    let _ = Arc::<()>::new(());
}
