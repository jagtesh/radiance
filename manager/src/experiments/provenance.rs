//! Best-effort identity of the executables that produced a Lab checkpoint.
use super::hex;
use ring::digest;
use serde::{Deserialize, Serialize};
use std::{
    fs::{File, Metadata},
    io::Read,
    os::unix::fs::MetadataExt,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Deserialize, Serialize)]
pub(super) struct GenerationProvenance {
    pub(super) generated_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) manager_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) engine_sha256: Option<String>,
}

#[derive(Clone, PartialEq, Eq)]
struct Identity {
    device: u64,
    inode: u64,
    size: u64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}

impl From<Metadata> for Identity {
    fn from(m: Metadata) -> Self {
        Self {
            device: m.dev(),
            inode: m.ino(),
            size: m.len(),
            mtime: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
            ctime: m.ctime(),
            ctime_nsec: m.ctime_nsec(),
        }
    }
}

// Hold the executable open for the particular worker that receives the request.
// An atomic rebuild or an idle worker restart can occur before the reply is published.
#[derive(Clone)]
pub(crate) struct WorkerExecutable {
    file: Arc<File>,
    identity: Identity,
}

impl WorkerExecutable {
    pub(crate) fn open(pid: u32) -> Option<Self> {
        let file = File::open(format!("/proc/{pid}/exe")).ok()?;
        let identity = file.metadata().ok()?.into();
        Some(Self {
            file: Arc::new(file),
            identity,
        })
    }
}

// Hash each executable once per observed file identity.
type HashCache = Mutex<Option<(Identity, String)>>;
static MANAGER_HASH: HashCache = Mutex::new(None);
static ENGINE_HASH: HashCache = Mutex::new(None);

fn binary_digest(mut file: &File, identity: Identity, cache: &HashCache) -> Option<String> {
    let mut cached = cache.lock().ok()?;
    if let Some((key, hash)) = cached.as_ref() {
        if key == &identity {
            return Some(hash.clone());
        }
    }
    let mut digest = digest::Context::new(&digest::SHA256);
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if Identity::from(file.metadata().ok()?) != identity {
        return None;
    }
    let hash = hex(digest.finish().as_ref());
    *cached = Some((identity, hash.clone()));
    Some(hash)
}

fn utc_timestamp(now: SystemTime) -> Option<String> {
    let elapsed = now.duration_since(UNIX_EPOCH).ok()?;
    let seconds: libc::time_t = elapsed.as_secs().try_into().ok()?;
    let mut utc = std::mem::MaybeUninit::uninit();
    // gmtime_r fills the caller's struct tm on success; it uses no shared buffer.
    let utc = unsafe {
        if libc::gmtime_r(&seconds, utc.as_mut_ptr()).is_null() {
            return None;
        }
        utc.assume_init()
    };
    Some(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        utc.tm_year + 1900,
        utc.tm_mon + 1,
        utc.tm_mday,
        utc.tm_hour,
        utc.tm_min,
        utc.tm_sec,
        elapsed.subsec_millis()
    ))
}

impl GenerationProvenance {
    pub(super) fn capture(engine: Option<&WorkerExecutable>) -> Option<Self> {
        let manager_sha256 = File::open("/proc/self/exe")
            .ok()
            .and_then(|file| binary_digest(&file, file.metadata().ok()?.into(), &MANAGER_HASH));
        Some(Self {
            generated_at: utc_timestamp(SystemTime::now())?,
            manager_sha256,
            engine_sha256: engine
                .and_then(|exe| binary_digest(&exe.file, exe.identity.clone(), &ENGINE_HASH)),
        })
    }
}
