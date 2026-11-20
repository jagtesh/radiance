//! Identity of the executables that produced a published Lab checkpoint.
use super::{assets, hex, Failure};
use ring::digest;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::File,
    io::Read,
    path::Path,
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Deserialize, Serialize)]
pub(super) struct GenerationProvenance {
    pub(super) generated_at: String,
    pub(super) manager_sha256: String,
    pub(super) engine_sha256: String,
}

// Only the two executable identities for this process are kept. Several requests
// can publish at once; each executable is streamed once per file identity.
type HashCache = Mutex<Option<(Value, String)>>;
static MANAGER_HASH: HashCache = Mutex::new(None);
static ENGINE_HASH: HashCache = Mutex::new(None);

fn binary_digest(path: &Path, pins: Option<&Value>, cache: &HashCache) -> Result<String, Failure> {
    let path = std::path::absolute(path).map_err(Failure::storage)?;
    let mut file = File::open(&path).map_err(Failure::storage)?;
    let identity = assets::file_identity(&path, &file.metadata().map_err(Failure::storage)?);
    if let Some(pins) = pins {
        if !pins["files"]
            .as_array()
            .is_some_and(|files| files.contains(&identity))
        {
            return Err(Failure::conflict(
                "engine binary changed before recording the checkpoint",
            ));
        }
    }
    let mut cached = cache
        .lock()
        .map_err(|_| Failure::storage("binary checksum lock poisoned"))?;
    if let Some((key, hash)) = cached.as_ref() {
        if key == &identity {
            return Ok(hash.clone());
        }
    }
    let mut digest = digest::Context::new(&digest::SHA256);
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(Failure::storage)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if assets::file_identity(&path, &file.metadata().map_err(Failure::storage)?) != identity {
        return Err(Failure::conflict(
            "executable changed while recording its checksum",
        ));
    }
    let hash = hex(digest.finish().as_ref());
    *cached = Some((identity, hash.clone()));
    Ok(hash)
}

fn utc_timestamp(now: SystemTime) -> Result<String, Failure> {
    let elapsed = now.duration_since(UNIX_EPOCH).map_err(Failure::storage)?;
    let seconds: libc::time_t = elapsed.as_secs().try_into().map_err(Failure::storage)?;
    let mut utc = std::mem::MaybeUninit::uninit();
    // gmtime_r fills the caller's struct tm on success; it uses no shared buffer.
    let utc = unsafe {
        if libc::gmtime_r(&seconds, utc.as_mut_ptr()).is_null() {
            return Err(Failure::storage(
                "could not format checkpoint UTC timestamp",
            ));
        }
        utc.assume_init()
    };
    Ok(format!(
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
    pub(super) fn capture(engine: &Path, pins: &Value) -> Result<Self, Failure> {
        Ok(Self {
            generated_at: utc_timestamp(SystemTime::now())?,
            manager_sha256: binary_digest(Path::new("/proc/self/exe"), None, &MANAGER_HASH)?,
            engine_sha256: binary_digest(engine, Some(pins), &ENGINE_HASH)?,
        })
    }
}
