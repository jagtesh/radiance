//! The manager's view of a worker's save (core/mempress/kvsave.h): enough to tell a complete
//! save from an empty or torn one, report it, and write it to a directory at the manager's own
//! stop. The layout comes from the contract (protocol.rs, core/manager_protocol.h).

use crate::protocol::*;
use std::fs::File;
use std::io;
use std::os::fd::{FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};

/// kvsave_sum (core/mempress/kvsave.cpp): FNV-1a 64 over 64-bit words in four lanes, folded with
/// the length, then a final mix.
pub fn sum(b: &[u8]) -> u64 {
    const P: u64 = 0x0000_0100_0000_01b3;
    let (mut h0, mut h1, mut h2, mut h3) =
        (0xcbf29ce484222325u64, 0x84222325cbf29ce4u64, 0x9ce484222325cbf2u64, 0x2325cbf29ce48422u64);
    let mut i = 0;
    while i + 32 <= b.len() {
        let w = |k: usize| u64::from_le_bytes(b[i + k * 8..i + k * 8 + 8].try_into().unwrap());
        h0 = (h0 ^ w(0)).wrapping_mul(P);
        h1 = (h1 ^ w(1)).wrapping_mul(P);
        h2 = (h2 ^ w(2)).wrapping_mul(P);
        h3 = (h3 ^ w(3)).wrapping_mul(P);
        i += 32;
    }
    let mut x = 0xcbf29ce484222325u64;
    for h in [h0, h1, h2, h3] {
        x = (x ^ h).wrapping_mul(P);
    }
    for &c in &b[i..] {
        x = (x ^ c as u64).wrapping_mul(P);
    }
    x = (x ^ b.len() as u64).wrapping_mul(P);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 29)
}

/// What a save's header says.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Peek {
    pub complete: bool,
    pub served: String,
    pub created_unix_ns: u64,
    pub pid: u64,
    pub entries: u64,
    pub snapshots: u64,
    pub data_bytes: u64,
    pub block_tokens: i64,
    /// The file's size, and the pages it holds (records a worker loaded are holes).
    pub file_bytes: u64,
    pub resident_bytes: u64,
}

fn u32_at(h: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(h[o..o + 4].try_into().unwrap())
}
fn u64_at(h: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(h[o..o + 8].try_into().unwrap())
}

/// A save laid across the pool's chunks (core/manager_protocol.h): logical offset L is chunk
/// L / chunk at L % chunk. A plain file is one chunk as long as the file.
#[derive(Clone, Copy)]
pub struct Chunks<'a> {
    pub fds: &'a [RawFd],
    pub chunk: u64,
}

fn file(fd: RawFd) -> std::mem::ManuallyDrop<File> {
    std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(fd) })
}

impl Chunks<'_> {
    pub fn capacity(&self) -> u64 {
        self.fds.len() as u64 * self.chunk
    }
    fn pieces(&self, off: u64, n: u64, mut f: impl FnMut(RawFd, u64, usize, usize) -> io::Result<()>) -> io::Result<()> {
        if self.chunk == 0 || off + n > self.capacity() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "past the chunks"));
        }
        let mut done = 0u64;
        while done < n {
            let at = off + done;
            let (k, inside) = (at / self.chunk, at % self.chunk);
            let len = (n - done).min(self.chunk - inside);
            f(self.fds[k as usize], inside, done as usize, len as usize)?;
            done += len;
        }
        Ok(())
    }
    pub fn read_at(&self, buf: &mut [u8], off: u64) -> io::Result<()> {
        self.pieces(off, buf.len() as u64, |fd, inside, done, len| file(fd).read_exact_at(&mut buf[done..done + len], inside))
    }
    pub fn write_at(&self, buf: &[u8], off: u64) -> io::Result<()> {
        self.pieces(off, buf.len() as u64, |fd, inside, done, len| file(fd).write_all_at(&buf[done..done + len], inside))
    }
    /// Pages the chunks hold (records a worker loaded are holes).
    pub fn resident(&self) -> u64 {
        self.fds.iter().map(|&fd| file(fd).metadata().map(|m| m.blocks() * 512).unwrap_or(0)).sum()
    }
}

/// Reads the header of the save in `fd`, a plain file (not consumed).
pub fn peek(fd: RawFd) -> Peek {
    let size = file(fd).metadata().map(|m| m.size()).unwrap_or(0);
    peek_chunks(Chunks { fds: &[fd], chunk: size.max(1) })
}

/// Reads the header of a save laid across `c`. `complete` is false for an empty, torn or
/// foreign save; the sizes are filled either way (file_bytes: the save's logical length when
/// complete, else the capacity).
pub fn peek_chunks(c: Chunks) -> Peek {
    let mut p = Peek { file_bytes: c.capacity(), resident_bytes: c.resident(), ..Default::default() };
    if c.capacity() < KVSAVE_HEADER_BYTES as u64 {
        return p;
    }
    let mut h = vec![0u8; KVSAVE_HEADER_BYTES];
    if c.read_at(&mut h, 0).is_err() {
        return p;
    }
    if &h[..8] != KVSAVE_MAGIC
        || u32_at(&h, KVSAVE_OFF_VERSION) != KVSAVE_VERSION
        || u32_at(&h, KVSAVE_OFF_HEADER_BYTES) as usize != KVSAVE_HEADER_BYTES
        || u64_at(&h, KVSAVE_OFF_HEADER_SUM) != sum(&h[..KVSAVE_OFF_HEADER_SUM])
    {
        return p;
    }
    let index_off = u64_at(&h, KVSAVE_OFF_INDEX_OFF);
    let index_bytes = u64_at(&h, KVSAVE_OFF_INDEX_BYTES);
    let end = index_off.saturating_add(index_bytes);
    if (index_off as usize) < KVSAVE_HEADER_BYTES || end > c.capacity() {
        return p;
    }
    let served = &h[KVSAVE_OFF_SERVED..KVSAVE_OFF_SERVED + KVSAVE_LEN_SERVED];
    let e = served.iter().position(|&x| x == 0).unwrap_or(served.len());
    p.served = String::from_utf8_lossy(&served[..e]).into_owned();
    p.created_unix_ns = u64_at(&h, KVSAVE_OFF_CREATED_NS);
    p.pid = u64_at(&h, KVSAVE_OFF_PID);
    p.entries = u64_at(&h, KVSAVE_OFF_N_ENTRIES);
    p.snapshots = u64_at(&h, KVSAVE_OFF_N_SNAPS);
    p.data_bytes = u64_at(&h, KVSAVE_OFF_DATA_BYTES);
    p.block_tokens = u64_at(&h, KVSAVE_OFF_BLOCK_TOKENS) as i64;
    p.file_bytes = end.div_ceil(4096) * 4096;
    p.complete = true;
    p
}

/// The file name prefix an engine of `served` uses (kvsave_prefix).
pub fn prefix(served: &str) -> String {
    let mut out: String = served
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() {
        out = "model".into();
    }
    out + "."
}

/// A new anonymous memory file, inheritable only through an explicit dup2 (close-on-exec).
pub fn memfd(name: &str) -> io::Result<OwnedFd> {
    let c = std::ffi::CString::new(name).unwrap();
    let fd = unsafe { libc::memfd_create(c.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Writes the save laid across `c` to `dir` as an ordinary save file an engine adopts, header last;
/// with `punch`, each copied piece's pages go back behind the copy.
pub fn persist(c: Chunks, dir: &Path, served: &str, punch: bool) -> io::Result<PathBuf> {
    let p = peek_chunks(c);
    if !p.complete {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a complete save"));
    }
    std::fs::create_dir_all(dir)?;
    // Named by the save's own time, not the persist's: an engine adopts the newest name first, and
    // a save its worker wrote to the directory after this one must win.
    let ns = if p.created_unix_ns > 0 {
        p.created_unix_ns as u128
    } else {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    };
    let name = format!("{}{}.{}.rkv", prefix(served), std::process::id(), ns);
    let final_path = dir.join(&name);
    let tmp = dir.join(format!("{name}.tmp"));
    let run = || -> io::Result<()> {
        let out = File::create(&tmp)?;
        let mut buf = vec![0u8; 8 << 20];
        let mut off = KVSAVE_HEADER_BYTES as u64;
        while off < p.file_bytes {
            let n = ((p.file_bytes - off) as usize).min(buf.len());
            c.read_at(&mut buf[..n], off)?;
            out.write_all_at(&buf[..n], off)?;
            if punch {
                let _ = c.pieces(off, n as u64, |fd, inside, _, len| {
                    unsafe {
                        libc::fallocate(fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, inside as i64, len as i64)
                    };
                    Ok(())
                });
            }
            off += n as u64;
        }
        c.read_at(&mut buf[..KVSAVE_HEADER_BYTES], 0)?;
        out.write_all_at(&buf[..KVSAVE_HEADER_BYTES], 0)?;
        out.sync_all()?;
        std::fs::rename(&tmp, &final_path)
    };
    match run() {
        Ok(()) => Ok(final_path),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// A complete save with `entries` empty records and no index payload, laid across `c`, for the
/// fake worker and the tests: what the manager checks is the header.
pub fn write_minimal(c: Chunks, served: &str, entries: u64) -> io::Result<()> {
    let data = entries * 4096;
    let index_off = KVSAVE_HEADER_BYTES as u64 + data;
    c.write_at(&[0u8; KVSAVE_HEADER_BYTES], 0)?;
    c.write_at(&vec![0x5au8; data as usize], KVSAVE_HEADER_BYTES as u64)?;
    let mut h = vec![0u8; KVSAVE_HEADER_BYTES];
    h[..8].copy_from_slice(KVSAVE_MAGIC);
    h[KVSAVE_OFF_VERSION..KVSAVE_OFF_VERSION + 4].copy_from_slice(&KVSAVE_VERSION.to_le_bytes());
    h[KVSAVE_OFF_HEADER_BYTES..KVSAVE_OFF_HEADER_BYTES + 4]
        .copy_from_slice(&(KVSAVE_HEADER_BYTES as u32).to_le_bytes());
    let ns = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64;
    h[KVSAVE_OFF_CREATED_NS..KVSAVE_OFF_CREATED_NS + 8].copy_from_slice(&ns.to_le_bytes());
    h[KVSAVE_OFF_PID..KVSAVE_OFF_PID + 8].copy_from_slice(&(std::process::id() as u64).to_le_bytes());
    let s = served.as_bytes();
    let n = s.len().min(KVSAVE_LEN_SERVED - 1);
    h[KVSAVE_OFF_SERVED..KVSAVE_OFF_SERVED + n].copy_from_slice(&s[..n]);
    h[KVSAVE_OFF_N_ENTRIES..KVSAVE_OFF_N_ENTRIES + 8].copy_from_slice(&entries.to_le_bytes());
    h[KVSAVE_OFF_INDEX_OFF..KVSAVE_OFF_INDEX_OFF + 8].copy_from_slice(&index_off.to_le_bytes());
    h[KVSAVE_OFF_DATA_BYTES..KVSAVE_OFF_DATA_BYTES + 8].copy_from_slice(&data.to_le_bytes());
    let hs = sum(&h[..KVSAVE_OFF_HEADER_SUM]);
    h[KVSAVE_OFF_HEADER_SUM..KVSAVE_OFF_HEADER_SUM + 8].copy_from_slice(&hs.to_le_bytes());
    c.write_at(&h, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn protocol_checksum_matches_the_engines_vectors() {
        let b: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        assert_eq!(sum(&b), KVSAVE_SUM_VECTOR_1000);
        assert_eq!(sum(&b[..0]), KVSAVE_SUM_VECTOR_0);
        assert_eq!(sum(&b[..37]), KVSAVE_SUM_VECTOR_37);
    }

    #[test]
    fn protocol_reads_the_golden_save_the_engine_writes() {
        // Written by the engine through 16 KiB chunks and laid end to end (the persisted form);
        // tests/manager_protocol_test.cpp checks the engine still reads the same file.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/kvsave/hotcache-v2.rkv");
        let f = File::open(path).unwrap();
        let p = peek(f.as_raw_fd());
        assert!(p.complete);
        assert_eq!(p.served, "radiance-swift");
        assert_eq!(p.entries, 3);
        assert_eq!(p.snapshots, 1);
        assert_eq!(p.block_tokens, 16);
    }

    fn chunks(n: usize, bytes: u64) -> Vec<OwnedFd> {
        (0..n)
            .map(|_| {
                let f = memfd("t").unwrap();
                unsafe { libc::fallocate(f.as_raw_fd(), 0, 0, bytes as i64) };
                f
            })
            .collect()
    }

    #[test]
    fn hot_cache_empty_torn_and_complete_saves_across_chunks() {
        let owned = chunks(5, 16 << 10);
        let fds: Vec<RawFd> = owned.iter().map(|f| f.as_raw_fd()).collect();
        let c = Chunks { fds: &fds, chunk: 16 << 10 };
        assert!(!peek_chunks(c).complete);
        write_minimal(c, "radiance-swift", 9).unwrap(); // 4 KiB header + 36 KiB: three chunks
        let p = peek_chunks(c);
        assert!(p.complete && p.entries == 9 && p.served == "radiance-swift", "{p:?}");
        assert_eq!(p.file_bytes, 40 << 10);
        // A flipped header byte is a torn save.
        c.write_at(&[0xff], 100).unwrap();
        assert!(!peek_chunks(c).complete);
        // More than the chunks hold is refused, not wrapped.
        assert!(write_minimal(c, "radiance-swift", 40).is_err());
    }

    #[test]
    fn hot_cache_persists_chunks_to_a_directory_and_punches_behind() {
        let owned = chunks(4, 64 << 10);
        let fds: Vec<RawFd> = owned.iter().map(|f| f.as_raw_fd()).collect();
        let c = Chunks { fds: &fds, chunk: 64 << 10 };
        write_minimal(c, "radiance-swift", 40).unwrap();
        let before = c.resident();
        let dir = std::env::temp_dir().join(format!("rm-persist-{}", std::process::id()));
        let path = persist(c, &dir, "radiance-swift", true).unwrap();
        assert!(path.file_name().unwrap().to_str().unwrap().starts_with("radiance-swift."));
        let f = File::open(&path).unwrap();
        let p = peek(f.as_raw_fd());
        assert!(p.complete && p.entries == 40, "{p:?}");
        assert_eq!(f.metadata().unwrap().len(), p.file_bytes);
        assert!(c.resident() < before);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hot_cache_prefix_matches_the_engines() {
        assert_eq!(prefix("radiance-swift"), "radiance-swift.");
        assert_eq!(prefix("swift.v2"), "swift_v2.");
        assert_eq!(prefix(""), "model.");
    }
}
