//! vmem-share-probe: M, the owner of GPU physical memory, in native Rust (docs/VMEM_SHARING_PROBE.md).
//!
//! M creates hsa_amd_vmem handles, exports them as dma-buf fds and passes the fds over a unix
//! socket (SCM_RIGHTS) to workers, which are the C++/HIP `vmem_share_probe --worker` from
//! tools/vmem_share_probe.hip (they import, map and run kernels). M never maps the memory and
//! makes no HIP call. The tests mirror the C++ M's, which stays as the cross-check.
//!
//!   cargo build --release
//!   flock /tmp/radiance-deploy.lock target/release/vmem-share-probe WORKER_EXE TEST [args]
//!   TEST: basic | survive [MiB] | share | release [granules] [rounds] | remap [granules] [rounds]
//!         | account | ctx | interop

mod hsa;
mod ipc;

use hsa::{Gpu, Runtime, VmemHandle};
use ipc::Worker;
use std::collections::HashSet;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::time::{Duration, Instant};

const MIB: usize = 1 << 20;
const G2: usize = 2 << 20;

/* ---------------- accounting ---------------- */
fn sysfs_dir() -> Option<String> {
    (0..16).map(|i| format!("/sys/class/drm/card{i}/device/")).find(|d| {
        std::fs::read_to_string(format!("{d}vendor")).map(|v| v.contains("0x1002")).unwrap_or(false)
            && std::path::Path::new(&format!("{d}mem_info_vram_used")).exists()
    })
}
fn sysfs_used(dir: &str) -> i64 {
    std::fs::read_to_string(format!("{dir}mem_info_vram_used")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(-1)
}
#[derive(Default, Debug)]
struct Fdinfo {
    total: i64,
    resident: i64,
    shared: i64,
    clients: usize,
}
fn fdinfo(pid: i32) -> Fdinfo {
    let mut r = Fdinfo::default();
    let mut seen = HashSet::new();
    let Ok(dir) = std::fs::read_dir(format!("/proc/{pid}/fdinfo")) else { return r };
    for e in dir.flatten() {
        let Ok(text) = std::fs::read_to_string(e.path()) else { continue };
        let (mut drv, mut client) = (None, None);
        let (mut total, mut resident, mut shared) = (0i64, 0i64, 0i64);
        for line in text.lines() {
            let Some((k, v)) = line.split_once(':') else { continue };
            let v = v.trim();
            let bytes = || {
                let mut it = v.split_whitespace();
                let n: i64 = it.next().and_then(|n| n.parse().ok()).unwrap_or(0);
                match it.next() { Some("KiB") => n << 10, Some("MiB") => n << 20, _ => n }
            };
            match k {
                "drm-driver" => drv = Some(v.to_string()),
                "drm-client-id" => client = Some(v.to_string()),
                "drm-total-vram" | "drm-memory-vram" => total = bytes(),
                "drm-resident-vram" => resident = bytes(),
                "drm-shared-vram" => shared = bytes(),
                _ => {}
            }
        }
        if drv.as_deref() != Some("amdgpu") {
            continue;
        }
        let Some(c) = client else { continue };
        if !seen.insert(c) {
            continue;
        }
        r.clients += 1;
        r.total += total;
        r.resident += resident;
        r.shared += shared;
    }
    r
}
fn rss_mib(pid: i32) -> i64 {
    std::fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<i64>().ok()))
        .map(|kb| kb / 1024)
        .unwrap_or(-1)
}
fn mib(b: i64) -> String {
    format!("{:.1} MiB", b as f64 / MIB as f64)
}
fn fdi(pid: i32) -> String {
    let f = fdinfo(pid);
    format!("total {} resident {} shared {} (clients {}) rss {} MiB", mib(f.total), mib(f.resident), mib(f.shared), f.clients, rss_mib(pid))
}
fn field(r: &str, key: &str) -> f64 {
    let k = format!("{key}=");
    r.find(&k).and_then(|p| r[p + k.len()..].split_whitespace().next()?.parse().ok()).unwrap_or(-1.0)
}
fn settle() {
    std::thread::sleep(Duration::from_millis(300));
}
fn me() -> i32 {
    std::process::id() as i32
}

/* ---------------- M's memory ---------------- */
/// A set of physical allocations M owns, with (optionally) one live export each.
struct Set<'rt> {
    each: usize,
    handles: Vec<VmemHandle<'rt>>,
    fds: Vec<OwnedFd>,
}
impl<'rt> Set<'rt> {
    fn new(gpu: &Gpu<'rt>, count: usize, each: usize) -> hsa::Result<Self> {
        let handles = (0..count).map(|_| gpu.vmem_create(each)).collect::<hsa::Result<Vec<_>>>()?;
        Ok(Set { each, handles, fds: Vec::new() })
    }
    fn export(&mut self) -> hsa::Result<f64> {
        let t = Instant::now();
        self.fds = self.handles.iter().map(|h| h.export()).collect::<hsa::Result<Vec<_>>>()?;
        Ok(t.elapsed().as_secs_f64() * 1e3)
    }
    fn borrowed(&self) -> Vec<BorrowedFd<'_>> {
        self.fds.iter().map(|f| f.as_fd()).collect()
    }
    /// Export if needed, hand to the worker; drop M's fds afterwards unless `keep`.
    fn give(&mut self, w: &Worker, keep: bool) -> String {
        if self.fds.is_empty() {
            self.export().expect("export");
        }
        let r = w.import(&self.borrowed(), self.each);
        if !keep {
            self.fds.clear();
        }
        r
    }
    fn bytes(&self) -> usize {
        self.each * self.handles.len()
    }
}

struct Ctx<'rt> {
    gpu: Gpu<'rt>,
    exe: String,
    sysfs: String,
}
impl Ctx<'_> {
    fn spawn(&self) -> Worker {
        Worker::spawn(&self.exe).expect("spawn worker")
    }
    fn used(&self) -> i64 {
        sysfs_used(&self.sysfs)
    }
}

/* ---------------- tests ---------------- */
fn t_basic(c: &Ctx) {
    println!("== basic: M creates and exports, W imports, maps, writes with a kernel, reads back");
    for (count, each) in [(32, G2), (1, 64 * MIB)] {
        let mut s = Set::new(&c.gpu, count, each).expect("create");
        let ex = s.export().expect("export");
        let w = c.spawn();
        let r = s.give(&w, false);
        let f = w.cmd("fill 1234");
        let ck = w.cmd("check 1234");
        println!("  {count} x {} MiB: export {ex:.3} ms; W {r}; {f}; {ck}", each / MIB);
        println!("  RESULT basic {count}x{}MiB {}", each / MIB, if field(&ck, "bad") == 0.0 { "PASS" } else { "FAIL" });
        w.reap(false);
    }
}

fn t_survive(c: &Ctx, total_mib: usize) {
    println!("== survive: W fills and exits (normally / SIGKILL); M holds the handles; W2 imports: intact? ({total_mib} MiB)");
    for each in [G2, 64 * MIB, total_mib * MIB] {
        let count = total_mib * MIB / each;
        let u0 = c.used();
        let mut s = Set::new(&c.gpu, count, each).expect("create");
        let u1 = c.used();
        let w1 = c.spawn();
        let r1 = s.give(&w1, false);
        w1.cmd("fill 1");
        let e1 = w1.reap(false);
        let w2 = c.spawn();
        let r2 = s.give(&w2, false);
        let c2 = w2.cmd("check 1");
        w2.cmd("fill 2");
        let e2 = w2.reap(true);
        settle();
        let w3 = c.spawn();
        let r3 = s.give(&w3, false);
        let c3 = w3.cmd("check 2");
        w3.reap(false);
        let gib = total_mib as f64 / 1024.0;
        println!("  {count} x {} MiB: sysfs +{} on create", each / MIB, mib(u1 - u0));
        println!("    W1 {r1} | exit {e1}\n    W2 {r2} | W1's data {c2} | exit {e2}\n    W3 {r3} | W2's data {c3}");
        println!(
            "  RESULT survive each={}MiB normal-exit {} sigkill {}; import+map per GiB: {:.2} / {:.2} / {:.2} ms",
            each / MIB,
            if field(&c2, "bad") == 0.0 { "PASS" } else { "FAIL" },
            if field(&c3, "bad") == 0.0 { "PASS" } else { "FAIL" },
            field(&r1, "total_ms") / gib,
            field(&r2, "total_ms") / gib,
            field(&r3, "total_ms") / gib
        );
    }
}

fn t_share(c: &Ctx) {
    println!("== share: two workers map the same handles at once");
    let mut s = Set::new(&c.gpu, 128, G2).expect("create");
    let (a, b) = (c.spawn(), c.spawn());
    s.give(&a, true);
    s.give(&b, false);
    a.cmd("fill 11");
    let bc = b.cmd("check 11");
    b.cmd("fill 22");
    let ac = a.cmd("check 22");
    println!("  B reads A's write: {bc}\n  A reads B's write: {ac}");
    println!("  M {}\n  A {}\n  B {}", fdi(me()), fdi(a.pid()), fdi(b.pid()));
    let ok = field(&bc, "bad") == 0.0 && field(&ac, "bad") == 0.0;
    println!("  RESULT share {}", if ok { "PASS" } else { "FAIL" });
    a.reap(false);
    b.reap(false);
}

fn t_release(c: &Ctx, ng: usize, rounds: usize) {
    println!("== release: refcount, sysfs, aliasing ({ng} x 2 MiB, {rounds} rounds per case)");
    {
        let mut s = Set::new(&c.gpu, ng, G2).expect("create");
        let w = c.spawn();
        s.give(&w, false);
        w.cmd("fill 5");
        settle();
        let u0 = c.used();
        drop(s); // M lets go of its handles (and has no fds left) while W maps
        settle();
        let u1 = c.used();
        let ck = w.cmd("check 5");
        println!("  M released while W maps: sysfs {:+.1} MiB; W's data {ck}", (u1 - u0) as f64 / MIB as f64);
        w.cmd("unmap 1 1");
        settle();
        let u2 = c.used();
        println!("  after W unmaps and releases: sysfs {:+.1} MiB (expect -{} MiB)", (u2 - u1) as f64 / MIB as f64, ng * 2);
        println!("  RESULT refcount {}", if field(&ck, "bad") == 0.0 { "PASS" } else { "FAIL" });
        w.reap(false);
    }
    for (ord, fl) in [("m_first", "none"), ("m_first", "w"), ("w_first", "none"), ("w_first", "w"), ("w_first", "m")] {
        let (mut worst, mut total) = (0, 0);
        for _ in 0..rounds {
            let mut s = Set::new(&c.gpu, ng, G2).expect("create");
            let w = c.spawn();
            let p = c.spawn(); // started before the release so its context does not take the freed pages
            s.give(&w, false);
            w.cmd("fillc 287454020");
            let unmap = if fl == "w" { "unmap 1 1" } else { "unmap 0 1" };
            if ord == "m_first" {
                drop(s);
                w.cmd(unmap);
            } else {
                w.cmd(unmap);
                drop(s);
                if fl == "m" {
                    c.gpu.flush_by_map().expect("flush");
                }
            }
            p.cmd(&format!("create {ng} {G2}"));
            p.cmd("fillc 572662306");
            w.cmd(&format!("create {ng} {G2}"));
            w.cmd("fillc 858993459");
            let al = field(&p.cmd("peekc 858993459"), "match") as i64;
            worst = worst.max(al);
            total += al;
            p.reap(false);
            w.reap(false);
        }
        println!("  RESULT alias order={ord} flush={fl}: worst {worst}/{ng} granules, total {total} over {rounds} rounds");
    }
}

fn t_remap(c: &Ctx, ng: usize, rounds: usize) {
    println!("== remap: W swaps shared X for shared Y at the same VA; X intact for others? ({ng} x 2 MiB, {rounds} rounds)");
    for flush in [false, true] {
        let (mut hit, mut worst) = (0, 0i64);
        for _ in 0..rounds {
            let mut x = Set::new(&c.gpu, ng, G2).expect("create");
            let mut y = Set::new(&c.gpu, ng, G2).expect("create");
            let (w, w2) = (c.spawn(), c.spawn());
            x.give(&w, true);
            w.cmd("fill 5");
            w.cmd(if flush { "unmap 1 1" } else { "unmap 0 1" });
            y.give(&w, false);
            w.cmd("fill 9");
            x.give(&w2, false);
            let bad = field(&w2.cmd("check 5"), "bad") as i64;
            hit += (bad > 0) as i32;
            worst = worst.max(bad);
            w.reap(false);
            w2.reap(false);
        }
        println!("  RESULT remap flush={}: X corrupted in {hit}/{rounds} rounds, worst {worst} of {} words", if flush { "w" } else { "none" }, ng * G2 / 4);
    }
}

fn t_account(c: &Ctx) {
    println!("== account: sysfs and fdinfo (512 MiB as 256 x 2 MiB)");
    let u0 = c.used();
    println!("  M after hsa_init: {}", fdi(me()));
    let mut s = Set::new(&c.gpu, 256, G2).expect("create");
    println!("  M created {}: sysfs {:+.1} MiB; M {}", mib(s.bytes() as i64), (c.used() - u0) as f64 / MIB as f64, fdi(me()));
    s.export().expect("export");
    println!("  M exported: M {}", fdi(me()));
    let a = c.spawn();
    let ua = c.used();
    s.give(&a, true);
    println!("  W1 mapped: sysfs {:+.1} MiB; M {}\n             W1 {}", (c.used() - ua) as f64 / MIB as f64, fdi(me()), fdi(a.pid()));
    let b = c.spawn();
    let ub = c.used();
    s.give(&b, false);
    println!("  W2 mapped: sysfs {:+.1} MiB; W1 {}\n             W2 {}", (c.used() - ub) as f64 / MIB as f64, fdi(a.pid()), fdi(b.pid()));
    a.reap(true);
    b.reap(false);
    drop(s);
    settle();
    println!("  all released: sysfs {:+.1} MiB vs start; M {}", (c.used() - u0) as f64 / MIB as f64, fdi(me()));
}

fn t_interop(c: &Ctx) {
    println!("== interop: hsa_amd_portable_export_dmabuf (pool allocation) + hsa_amd_interop_map_buffer");
    let buf = c.gpu.pool_alloc(64 * MIB).expect("pool alloc");
    let (fd, off) = buf.export_dmabuf().expect("export");
    let w = c.spawn();
    let im = w.send_fd("interop", fd.as_fd());
    println!("  W: {im} (offset {off})");
    w.cmd("fill 77");
    let c1 = w.cmd("check 77");
    drop(fd);
    drop(buf);
    settle();
    let c2 = w.cmd("check 77");
    println!("  W {c1}; after M freed: {c2}");
    println!(
        "  RESULT interop map {}, survives M's free {}",
        if field(&c1, "bad") == 0.0 { "PASS" } else { "FAIL" },
        if field(&c2, "bad") == 0.0 { "PASS" } else { "FAIL" }
    );
    w.cmd("interop_unmap");
    w.reap(false);
}

fn t_ctx(sysfs: &str) {
    println!("== ctx: M's own cost (native Rust, HSA only, no HIP loaded)");
    let u0 = sysfs_used(sysfs);
    println!("  before hsa_init: {}", fdi(me()));
    let t = Instant::now();
    let rt = Runtime::init().expect("hsa_init");
    let gpu = rt.first_gpu().expect("gpu");
    println!("  after hsa_init ({:.0} ms): sysfs {:+.1} MiB; {}", t.elapsed().as_secs_f64() * 1e3, (sysfs_used(sysfs) - u0) as f64 / MIB as f64, fdi(me()));
    let mut s = Set::new(&gpu, 1, G2).expect("create");
    s.export().expect("export");
    println!("  holding one 2 MiB handle, exported: {}", fdi(me()));
    let mut big = Set::new(&gpu, 256, G2).expect("create");
    big.export().expect("export");
    println!("  holding 257 handles (514 MiB), exported: {}", fdi(me()));
    let t = Instant::now();
    for _ in 0..200 {
        gpu.flush_by_map().expect("flush");
    }
    println!("  flush_by_map: {:.3} ms each", t.elapsed().as_secs_f64() * 1e3 / 200.0);
    let libs = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    println!("  amdhip64 mapped in M: {}", libs.contains("amdhip64"));
    drop(big);
    drop(s);
    // drop(rt) here before `gpu`'s borrowers would not compile: the handles borrow the runtime.
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} WORKER_EXE basic|survive [MiB]|share|release [g] [rounds]|remap [g] [rounds]|account|ctx|interop", args[0]);
        std::process::exit(1);
    }
    let sysfs = sysfs_dir().expect("no amdgpu sysfs");
    let num = |i: usize, d: usize| args.get(i).and_then(|a| a.parse().ok()).unwrap_or(d);
    if args[2] == "ctx" {
        return t_ctx(&sysfs);
    }
    let rt = Runtime::init().expect("hsa_init");
    let gpu = rt.first_gpu().expect("gpu");
    // RUNTIME_ALLOC_GRANULE reads 4 KiB on this card; the probe uses 2 MiB handles anyway (what the
    // engine commits, and the block size of the Stage 5 aliasing results).
    let granule = gpu.granule().expect("granule");
    let c = Ctx { gpu, exe: args[1].clone(), sysfs };
    println!("sysfs {}; vram used {}; pool granule {granule} B", c.sysfs, mib(c.used()));
    match args[2].as_str() {
        "basic" => t_basic(&c),
        "survive" => t_survive(&c, num(3, 1024)),
        "share" => t_share(&c),
        "release" => t_release(&c, num(3, 64), num(4, 5)),
        "remap" => t_remap(&c, num(3, 64), num(4, 5)),
        "account" => t_account(&c),
        "interop" => t_interop(&c),
        t => {
            eprintln!("unknown test {t}");
            std::process::exit(1);
        }
    }
}
