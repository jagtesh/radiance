/* kvsave.cpp -- the save file and an engine's adopted saves; see kvsave.h. */
#include "mempress/kvsave.h"

#include "manager_protocol.h"
#include "rad_internal.h"

#include <unordered_set>
#include <dirent.h>
#include <fcntl.h>
#include <linux/falloc.h>
#include <linux/magic.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace rad::mp {

namespace {

constexpr char     kMagic[8] = { 'R', 'A', 'D', 'K', 'V', 'S', 'A', 'V' };
constexpr uint32_t kVersion = 1;
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kHeaderBytes = 4096;
constexpr uint64_t kStaging = 8ull << 20;   /* the writer's and O_DIRECT reader's buffer */
constexpr const char* kExt = ".rkv";
constexpr const char* kTmpExt = ".rkv.tmp";

#pragma pack(push, 1)
struct FileHeader {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t created_unix_ns;
    uint64_t pid;
    char     served[256];
    char     lineage[128];
    uint64_t layout_hash;
    int64_t  entry_bytes;
    int64_t  block_tokens;
    int64_t  snapshot_bytes;
    uint64_t n_entries;
    uint64_t n_snaps;
    uint64_t index_off;
    uint64_t index_bytes;
    uint64_t index_sum;
    uint64_t data_bytes;
    uint32_t tier;              /* 0 tmpfs, 1 disk */
    uint32_t flags;
    /* Stage 7 (spill files that outlive a process) will need fields here; zero until then. */
    uint8_t  spill_reserved[256];
    char     layout[3328];      /* SaveIdentity::layout, cut to fit; the hash covers all of it */
    uint64_t header_sum;        /* kvsave_sum over everything above */
};
struct EntryRec {
    uint64_t hi, lo, phi, plo;
    uint64_t age_ns;
    uint32_t depth, n_tokens;
    uint64_t off, bytes, sum;
};
struct SnapRec {
    uint64_t hi, lo;
    int64_t  pos;
    uint64_t age_ns;
    uint64_t off, bytes, sum;
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == kHeaderBytes, "the save header is one page");
/* radiance manager reads this header itself (core/manager_protocol.h). */
static_assert(kHeaderBytes == RAD_KVSAVE_HEADER_BYTES && kVersion == RAD_KVSAVE_VERSION, "manager_protocol.h");
static_assert(offsetof(FileHeader, version) == RAD_KVSAVE_OFF_VERSION, "manager_protocol.h");
static_assert(offsetof(FileHeader, header_bytes) == RAD_KVSAVE_OFF_HEADER_BYTES, "manager_protocol.h");
static_assert(offsetof(FileHeader, created_unix_ns) == RAD_KVSAVE_OFF_CREATED_NS, "manager_protocol.h");
static_assert(offsetof(FileHeader, pid) == RAD_KVSAVE_OFF_PID, "manager_protocol.h");
static_assert(offsetof(FileHeader, served) == RAD_KVSAVE_OFF_SERVED, "manager_protocol.h");
static_assert(sizeof(FileHeader::served) == RAD_KVSAVE_LEN_SERVED, "manager_protocol.h");
static_assert(offsetof(FileHeader, block_tokens) == RAD_KVSAVE_OFF_BLOCK_TOKENS, "manager_protocol.h");
static_assert(offsetof(FileHeader, n_entries) == RAD_KVSAVE_OFF_N_ENTRIES, "manager_protocol.h");
static_assert(offsetof(FileHeader, n_snaps) == RAD_KVSAVE_OFF_N_SNAPS, "manager_protocol.h");
static_assert(offsetof(FileHeader, index_off) == RAD_KVSAVE_OFF_INDEX_OFF, "manager_protocol.h");
static_assert(offsetof(FileHeader, index_bytes) == RAD_KVSAVE_OFF_INDEX_BYTES, "manager_protocol.h");
static_assert(offsetof(FileHeader, data_bytes) == RAD_KVSAVE_OFF_DATA_BYTES, "manager_protocol.h");
static_assert(offsetof(FileHeader, header_sum) == RAD_KVSAVE_OFF_HEADER_SUM, "manager_protocol.h");

uint64_t up(uint64_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

uint64_t unix_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

uint64_t fnv_str(const std::string& s, uint64_t h = 0xcbf29ce484222325ull) {
    for (unsigned char c : s) h = (h ^ c) * 0x100000001b3ull;
    return h;
}

void copy_str(char* dst, size_t cap, const std::string& s) {
    std::memset(dst, 0, cap);
    std::memcpy(dst, s.data(), std::min(cap - 1, s.size()));
}

std::string str_of(const char* p, size_t cap) { return std::string(p, strnlen(p, cap)); }

bool ends_with(const std::string& s, const char* e) {
    const size_t n = std::strlen(e);
    return s.size() >= n && s.compare(s.size() - n, n, e) == 0;
}

/* `<prefix><pid>.<ns><ext>`: the pid and time, or false. */
bool parse_name(const std::string& name, size_t prefix_len, const char* ext, uint64_t* pid,
                uint64_t* ns) {
    if (!ends_with(name, ext) || name.size() <= prefix_len + std::strlen(ext)) return false;
    const std::string mid = name.substr(prefix_len, name.size() - prefix_len - std::strlen(ext));
    const size_t dot = mid.find('.');
    if (dot == std::string::npos || dot == 0 || dot + 1 >= mid.size()) return false;
    for (size_t i = 0; i < mid.size(); ++i)
        if (i != dot && (mid[i] < '0' || mid[i] > '9')) return false;
    *pid = std::strtoull(mid.c_str(), nullptr, 10);
    *ns = std::strtoull(mid.c_str() + dot + 1, nullptr, 10);
    return true;
}

/* A save's name without its served prefix: the pid and time. The served prefix may itself hold
 * dots, so the last two numeric fields are taken. */
bool parse_tail(const std::string& name, const char* ext, uint64_t* pid, uint64_t* ns) {
    if (!ends_with(name, ext)) return false;
    const std::string stem = name.substr(0, name.size() - std::strlen(ext));
    const size_t b = stem.rfind('.');
    if (b == std::string::npos || b == 0) return false;
    const size_t a = stem.rfind('.', b - 1);
    if (a == std::string::npos) return false;
    return parse_name(name, a + 1, ext, pid, ns);
}

bool pread_all(int fd, void* dst, uint64_t n, uint64_t off) {
    char* p = (char*)dst;
    while (n > 0) {
        const ssize_t got = ::pread(fd, p, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        p += got;
        off += (uint64_t)got;
        n -= (uint64_t)got;
    }
    return true;
}

bool pwrite_all(int fd, const void* src, uint64_t n, uint64_t off) {
    const char* p = (const char*)src;
    while (n > 0) {
        const ssize_t put = ::pwrite(fd, p, (size_t)std::min<uint64_t>(n, 1ull << 30), (off_t)off);
        if (put < 0 && errno == EINTR) continue;
        if (put <= 0) return false;
        p += put;
        off += (uint64_t)put;
        n -= (uint64_t)put;
    }
    return true;
}

bool on_tmpfs(int fd) {
    struct statfs sf {};
    return ::fstatfs(fd, &sf) == 0 && (uint64_t)sf.f_type == (uint64_t)TMPFS_MAGIC;
}

}  /* namespace */

/* ------------------------------------------------------------------ checksum */

void KvSum::update(const void* p, size_t n) {
    constexpr uint64_t P = 0x100000001b3ull;
    const unsigned char* b = (const unsigned char*)p;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        std::memcpy(w, b + i, 32);
        h_[0] = (h_[0] ^ w[0]) * P;
        h_[1] = (h_[1] ^ w[1]) * P;
        h_[2] = (h_[2] ^ w[2]) * P;
        h_[3] = (h_[3] ^ w[3]) * P;
    }
    /* Only the last piece may leave a tail (the class's contract). */
    tail_n_ = (uint32_t)(n - i);
    std::memcpy(tail_, b + i, tail_n_);
    n_ += n;
}

uint64_t KvSum::finish() const {
    constexpr uint64_t P = 0x100000001b3ull;
    uint64_t x = 0xcbf29ce484222325ull;
    for (uint64_t h : h_) x = (x ^ h) * P;
    for (uint32_t i = 0; i < tail_n_; ++i) x = (x ^ tail_[i]) * P;
    x = (x ^ n_) * P;
    /* spread the high bits, which a multiply never carries down */
    x ^= x >> 31;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 29);
}

uint64_t kvsave_sum(const void* p, size_t n) {
    KvSum s;
    s.update(p, n);
    return s.finish();
}

/* ------------------------------------------------------------------ identity */

/* What changes the numbers computed for the same tokens (audit 2026-11-16 §3.8). Not the build:
 * a rebuilt engine adopts its predecessor's saves (documented in kvsave.h), and not anything that
 * only moves memory around. A new option that changes what the model computes belongs here, and in
 * mempress_host_test's list.
 *   kv, state      the cache dtypes
 *   attn_prefill   lossy fp8 operands in prefill attention
 *   tp, wire, split  the ranks, the all-reduce payload and where it starts, the attention split
 *   kernels        the kernel libraries, in order (another library is another arithmetic)
 *   spec, tree, coupling, ngram, short, window  the decode mode: how many rows a verify step
 *                  carries and which drafter path fills them
 *   span           how many checkpoint intervals a prefill step carries
 *   prefetch       the GEMM weight prefetch (another code path through the kernels)
 *   calib          activations recorded through the calibration hooks
 *   resize         the image resize's rounding (--resize-fma): an image's embeddings, so the KV of
 *                  every prefix holding a picture */
std::string kv_numerics_key(const Config& cfg) {
    std::string kernels;
    for (const std::string& k : cfg.kernel_hierarchy) kernels += (kernels.empty() ? "" : ",") + k;
    return fmt("kv=%s tp=%d state=%s attn_prefill=%s wire=%s/%lld split=%s kernels=%s spec=%d tree=%d coupling=%d "
               "ngram=%d/%lld short=%d window=%d span=%lld prefetch=%d calib=%s/%lld:%lld resize=%s",
               cfg.kv_cache_dtype.c_str(), cfg.tp, cfg.state_cache_dtype.c_str(),
               attn_prefill_fp8_name(cfg.attn_prefill_fp8), cfg.tp_wire_exact ? "exact" : "wht6",
               (long long)cfg.tp_wire_min_kb, cfg.tp_attn_rows ? "rows" : "heads", kernels.c_str(), (int)cfg.n_spec,
               (int)cfg.draft_tree, cfg.draft_coupling ? 1 : 0, cfg.draft_ngram_first ? 1 : 0,
               (long long)cfg.draft_ngram_max, (int)cfg.draft_short_from, (int)cfg.draft_window,
               (long long)cfg.prefill_span, cfg.weight_prefetch ? 1 : 0, cfg.calib_dir.c_str(),
               (long long)cfg.calib_layer_lo, (long long)cfg.calib_layer_hi, cfg.resize_fma ? "fused" : "unfused");
}

uint64_t SaveIdentity::layout_hash() const {
    uint64_t h = fnv_str(layout);
    h = fnv_str(std::to_string(entry_bytes), h);
    h = fnv_str(std::to_string(block_tokens), h);
    return fnv_str(std::to_string(snapshot_bytes), h);
}

std::string kvsave_prefix(const std::string& served) {
    std::string out;
    for (char c : served) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                        c == '-' || c == '_';
        out += ok ? c : '_';
    }
    if (out.empty()) out = "model";
    return out + ".";
}

/* ------------------------------------------------------------------ the manager's chunks */

ChunkList::~ChunkList() {
    for (int fd : fds_)
        if (fd >= 0) ::close(fd);
}

/* Calls f(fd, chunk offset, buffer offset, length) for each chunk piece of [off, off + n). */
template <class F>
static bool each_piece(const std::vector<int>& fds, uint64_t cb, uint64_t off, uint64_t n, F&& f) {
    if (cb == 0 || off + n > (uint64_t)fds.size() * cb) return false;
    for (uint64_t done = 0; done < n;) {
        const uint64_t at = off + done, k = at / cb, in = at % cb, len = std::min(n - done, cb - in);
        if (!f(fds[(size_t)k], in, done, len)) return false;
        done += len;
    }
    return true;
}

bool ChunkList::write(const void* p, uint64_t n, uint64_t off) const {
    return each_piece(fds_, bytes_, off, n, [p](int fd, uint64_t in, uint64_t done, uint64_t len) {
        return pwrite_all(fd, (const char*)p + done, len, in);
    });
}

bool ChunkList::read(void* p, uint64_t n, uint64_t off) const {
    return each_piece(fds_, bytes_, off, n, [p](int fd, uint64_t in, uint64_t done, uint64_t len) {
        return pread_all(fd, (char*)p + done, len, in);
    });
}

void ChunkList::punch(uint64_t off, uint64_t n) const {
    n = std::min(n, capacity() > off ? capacity() - off : 0);
    (void)each_piece(fds_, bytes_, off, n, [](int fd, uint64_t in, uint64_t, uint64_t len) {
        (void)::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)in, (off_t)len);
        return true;
    });
}

/* ------------------------------------------------------------------ writing */

SaveWriter::~SaveWriter() {
    if (fd_ >= 0) abort();
    stop_writer();
    std::free(buf_);
}

bool SaveWriter::open(const std::string& dir, const std::string& final_name, bool disk,
                      std::string* why) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    final_ = dir + "/" + final_name;
    tmp_ = final_ + ".tmp";
    disk_ = disk;
    const int base = O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC;
    fd_ = -1;
    if (disk) {
        fd_ = ::open(tmp_.c_str(), base | O_DIRECT, 0644);
        direct_ = fd_ >= 0;
    }
    if (fd_ < 0) fd_ = ::open(tmp_.c_str(), base, 0644);
    if (fd_ < 0) {
        if (why) *why = fmt("cannot create %s: %s", tmp_.c_str(), std::strerror(errno));
        return false;
    }
    if (!buf_) {
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, kStaging) != 0) {
            if (why) *why = "no memory for the write buffer";
            abort();
            return false;
        }
        buf_ = (char*)p;
        cap_ = kStaging;
    }
    fill_ = 0;
    pos_ = kHeaderBytes;   /* the header is written last, at 0 */
    return true;
}

bool SaveWriter::open_chunks(std::shared_ptr<ChunkList> chunks, const std::string& label, std::string* why) {
    final_ = label;
    tmp_.clear();
    disk_ = false;
    direct_ = false;
    if (!chunks || chunks->count() == 0 || chunks->capacity() < 2 * kHeaderBytes) {
        if (why) *why = label + ": no room in the chunks";
        return false;
    }
    /* A descriptor of the first chunk keeps the writer's open/closed state as for a file. */
    fd_ = ::fcntl(chunks->fd(0), F_DUPFD_CLOEXEC, 0);
    if (fd_ < 0) {
        if (why) *why = fmt("%s: the first chunk is not open: %s", label.c_str(), std::strerror(errno));
        return false;
    }
    chunks_ = std::move(chunks);
    writer_stop_ = writer_failed_ = writer_busy_ = false;
    queued_ = written_ = 0;
    jobs_.clear();
    timing_ = Timing{};
    writer_ = std::thread([this] {
        std::unique_lock<std::mutex> lk(wmu_);
        for (;;) {
            wcv_.wait(lk, [this] { return writer_stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;   /* stopped and drained */
            const Job j = jobs_.front();
            jobs_.pop_front();
            writer_busy_ = true;
            lk.unlock();
            const uint64_t t0 = rad_mono_ns();
            const bool ok = chunks_->write(j.p, j.n, j.off);
            const uint64_t dt = rad_mono_ns() - t0;
            lk.lock();
            timing_.write_ns += dt;
            ++written_;
            writer_failed_ = writer_failed_ || !ok;
            writer_busy_ = false;
            wcv_.notify_all();
        }
    });
    /* Chunks are reused: an older save's header must not survive a torn one. */
    static const char zero[kHeaderBytes] = {};
    if (!chunks_->write(zero, kHeaderBytes, 0)) {
        if (why) *why = label + ": cannot write the first chunk";
        abort();
        return false;
    }
    if (!buf_) {
        void* p = nullptr;
        if (posix_memalign(&p, kAlign, kStaging) != 0) {
            if (why) *why = "no memory for the write buffer";
            abort();
            return false;
        }
        buf_ = (char*)p;
        cap_ = kStaging;
    }
    fill_ = 0;
    pos_ = kHeaderBytes;
    return true;
}

bool SaveWriter::put_at(const void* p, uint64_t n, uint64_t off) {
    return chunks_ ? chunks_->write(p, n, off) : pwrite_all(fd_, p, n, off);
}

/* The writer keeps a few records in flight: enough to hide one checksum behind one write. */
constexpr size_t kWriterDepth = 8;

bool SaveWriter::drain() {
    if (!writer_.joinable()) return !writer_failed_;
    const uint64_t t0 = rad_mono_ns();
    std::unique_lock<std::mutex> lk(wmu_);
    wcv_.wait(lk, [this] { return jobs_.empty() && !writer_busy_; });
    timing_.wait_ns += rad_mono_ns() - t0;
    return !writer_failed_;
}

bool SaveWriter::wait_written(uint64_t n) {
    if (!writer_.joinable()) return !writer_failed_;
    const uint64_t t0 = rad_mono_ns();
    std::unique_lock<std::mutex> lk(wmu_);
    wcv_.wait(lk, [this, n] { return written_ >= n || writer_failed_; });
    timing_.wait_ns += rad_mono_ns() - t0;
    return !writer_failed_;
}

void SaveWriter::stop_writer() {
    if (!writer_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(wmu_);
        writer_stop_ = true;
    }
    wcv_.notify_all();
    writer_.join();
}

bool SaveWriter::flush(bool) {
    if (fill_ == 0) return true;
    /* Every record is padded to the page, so a flush is whole pages, as O_DIRECT needs. */
    const uint64_t n = up(fill_);
    if (n > fill_) std::memset(buf_ + fill_, 0, n - fill_);
    if (!put_at(buf_, n, pos_)) return false;
    pos_ += n;
    fill_ = 0;
    return true;
}

bool SaveWriter::put(const void* p, uint64_t n) {
    const char* s = (const char*)p;
    while (n > 0) {
        const uint64_t c = std::min(cap_ - fill_, n);
        if (s) std::memcpy(buf_ + fill_, s, c);
        else std::memset(buf_ + fill_, 0, c);
        fill_ += c;
        n -= c;
        if (s) s += c;
        if (fill_ == cap_ && !flush(false)) return false;
    }
    return true;
}

bool SaveWriter::add(const void* data, uint64_t bytes, uint64_t* off, uint64_t* sum, bool known) {
    if (fd_ < 0 || !data) return false;
    if (!known) {
        const uint64_t t0 = rad_mono_ns();
        *sum = kvsave_sum(data, bytes);
        timing_.sum_ns += rad_mono_ns() - t0;
    }
    if (chunks_) {
        /* Straight from the caller's memory into the manager's pre-faulted pages (docs/MANAGER.md
         * §7): a staging copy would only add a pass. The padding is left as it is. */
        if (!flush(true)) return false;
        *off = pos_;
        if (pos_ + bytes > chunks_->capacity()) return false;
        {
            const uint64_t tw = rad_mono_ns();
            std::unique_lock<std::mutex> lk(wmu_);
            wcv_.wait(lk, [this] { return jobs_.size() < kWriterDepth; });
            timing_.wait_ns += rad_mono_ns() - tw;
            if (writer_failed_) return false;
            jobs_.push_back({ data, bytes, pos_ });
            ++queued_;
        }
        wcv_.notify_all();
        pos_ += up(bytes);
        return true;
    }
    *off = pos_ + fill_;
    if (!put(data, bytes)) return false;
    const uint64_t pad = up(bytes) - bytes;
    return pad == 0 || put(nullptr, pad);
}

bool SaveWriter::finish(const SaveIdentity& id, const std::vector<SavedEntryMeta>& entries,
                        const std::vector<SavedSnapMeta>& snaps, std::string* why) {
    if (fd_ < 0) return false;
    /* Every record written before the index and the header that make the save complete. */
    if (!drain()) {
        if (why) *why = final_ + ": a record could not be written";
        abort();
        return false;
    }
    stop_writer();
    std::vector<char> index;
    index.reserve(entries.size() * (sizeof(EntryRec) + (size_t)id.block_tokens * 4) +
                  snaps.size() * sizeof(SnapRec));
    for (const SavedEntryMeta& e : entries) {
        EntryRec r {};
        r.hi = e.key.hi; r.lo = e.key.lo; r.phi = e.parent.hi; r.plo = e.parent.lo;
        r.age_ns = e.age_ns; r.depth = e.depth; r.n_tokens = (uint32_t)e.tokens.size();
        r.off = e.off; r.bytes = e.bytes; r.sum = e.sum;
        const char* rp = (const char*)&r;
        index.insert(index.end(), rp, rp + sizeof r);
        const char* tp = (const char*)e.tokens.data();
        index.insert(index.end(), tp, tp + e.tokens.size() * sizeof(int32_t));
    }
    for (const SavedSnapMeta& s : snaps) {
        SnapRec r {};
        r.hi = s.key.hi; r.lo = s.key.lo; r.pos = s.pos; r.age_ns = s.age_ns;
        r.off = s.off; r.bytes = s.bytes; r.sum = s.sum;
        const char* rp = (const char*)&r;
        index.insert(index.end(), rp, rp + sizeof r);
    }
    const uint64_t data_bytes = pos_ + fill_ - kHeaderBytes;
    const uint64_t index_off = pos_ + fill_;
    if (!put(index.data(), index.size()) || !put(nullptr, up(index.size()) - index.size()) ||
        !flush(true)) {
        if (why) *why = fmt("writing %s: %s", tmp_.c_str(), std::strerror(errno));
        abort();
        return false;
    }
    FileHeader* h = (FileHeader*)buf_;   /* aligned, as an O_DIRECT write needs */
    std::memset(h, 0, sizeof *h);
    std::memcpy(h->magic, kMagic, sizeof kMagic);
    h->version = kVersion;
    h->header_bytes = (uint32_t)kHeaderBytes;
    h->created_unix_ns = unix_ns();
    h->pid = (uint64_t)::getpid();
    copy_str(h->served, sizeof h->served, id.served);
    copy_str(h->lineage, sizeof h->lineage, id.lineage);
    h->layout_hash = id.layout_hash();
    h->entry_bytes = id.entry_bytes;
    h->block_tokens = id.block_tokens;
    h->snapshot_bytes = id.snapshot_bytes;
    h->n_entries = entries.size();
    h->n_snaps = snaps.size();
    h->index_off = index_off;
    h->index_bytes = index.size();
    h->index_sum = kvsave_sum(index.data(), index.size());
    h->data_bytes = data_bytes;
    h->tier = disk_ ? 1 : 0;
    copy_str(h->layout, sizeof h->layout, id.layout);
    h->header_sum = kvsave_sum(h, offsetof(FileHeader, header_sum));
    if (!put_at(h, kHeaderBytes, 0) || (disk_ && ::fdatasync(fd_) != 0)) {
        if (why) *why = fmt("writing %s: %s", tmp_.c_str(), std::strerror(errno));
        abort();
        return false;
    }
    ::close(fd_);
    fd_ = -1;
    if (chunks_) return true;   /* the header written last is what makes it complete */
    if (::rename(tmp_.c_str(), final_.c_str()) != 0) {
        if (why) *why = fmt("renaming %s: %s", tmp_.c_str(), std::strerror(errno));
        ::unlink(tmp_.c_str());
        return false;
    }
    return true;
}

void SaveWriter::abort() {
    stop_writer();
    if (fd_ >= 0 && chunks_) {
        static const char zero[kHeaderBytes] = {};
        (void)chunks_->write(zero, kHeaderBytes, 0);
    }
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    if (!tmp_.empty() && !chunks_) ::unlink(tmp_.c_str());
}

/* ------------------------------------------------------------------ reading */

SavedFile::~SavedFile() {
    if (fd_ >= 0) ::close(fd_);
    if (dfd_ >= 0) ::close(dfd_);
    std::free(bounce_);
}

std::unique_ptr<SavedFile> SavedFile::open(const std::string& path, const SaveIdentity& want,
                                           std::vector<SavedEntryMeta>* entries,
                                           std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                           std::string* why) {
    *mismatch = false;
    entries->clear();
    snaps->clear();
    auto f = std::unique_ptr<SavedFile>(new SavedFile());
    f->path_ = path;
    /* Read-write: a tmpfs file gives loaded records' pages back (release). */
    f->fd_ = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (f->fd_ < 0) f->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (f->fd_ < 0) {
        *why = fmt("cannot open: %s", std::strerror(errno));
        return nullptr;
    }
    return open_open(std::move(f), want, entries, snaps, mismatch, why);
}

std::unique_ptr<SavedFile> SavedFile::open_chunks(std::shared_ptr<ChunkList> chunks, const std::string& label,
                                                  const SaveIdentity& want, std::vector<SavedEntryMeta>* entries,
                                                  std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                                  std::string* why) {
    *mismatch = false;
    entries->clear();
    snaps->clear();
    if (!chunks || chunks->count() == 0) {
        *why = "no chunks";
        return nullptr;
    }
    auto f = std::unique_ptr<SavedFile>(new SavedFile());
    f->path_ = label;
    f->linked_ = false;   /* nothing to unlink: the manager holds the chunks */
    f->fd_ = ::fcntl(chunks->fd(0), F_DUPFD_CLOEXEC, 0);
    if (f->fd_ < 0) {
        *why = fmt("the first chunk is not open: %s", std::strerror(errno));
        return nullptr;
    }
    f->chunks_ = std::move(chunks);
    return open_open(std::move(f), want, entries, snaps, mismatch, why);
}

bool SavedFile::get_at(void* p, uint64_t n, uint64_t off) const {
    return chunks_ ? chunks_->read(p, n, off) : pread_all(fd_, p, n, off);
}

static bool fd_extents(int fd, uint64_t base, uint64_t len, std::vector<std::pair<uint64_t, uint64_t>>* out);

std::unique_ptr<SavedFile> SavedFile::open_open(std::unique_ptr<SavedFile> f, const SaveIdentity& want,
                                                std::vector<SavedEntryMeta>* entries,
                                                std::vector<SavedSnapMeta>* snaps, bool* mismatch,
                                                std::string* why) {
    struct stat st {};
    if (::fstat(f->fd_, &st) != 0) {
        *why = fmt("cannot stat: %s", std::strerror(errno));
        return nullptr;
    }
    f->file_bytes_ = f->chunks_ ? f->chunks_->capacity() : (uint64_t)st.st_size;
    f->shm_ = f->chunks_ ? true : on_tmpfs(f->fd_);
    auto bad = [&](const std::string& w) -> std::unique_ptr<SavedFile> {
        *mismatch = true;
        *why = w;
        return nullptr;
    };
    uint64_t tm = rad_mono_ns();
    auto lap = [&tm](double* into) { const uint64_t n = rad_mono_ns(); *into += (double)(n - tm) / 1e6; tm = n; };
    FileHeader h {};
    if (f->file_bytes_ < kHeaderBytes || !f->get_at(&h, sizeof h, 0))
        return bad("shorter than a header");
    if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) return bad("not a save file");
    if (h.version != kVersion || h.header_bytes != kHeaderBytes)
        return bad(fmt("format version %u, this build reads %u", h.version, kVersion));
    if (h.header_sum != kvsave_sum(&h, offsetof(FileHeader, header_sum)))
        return bad("the header's checksum does not match");
    const std::string served = str_of(h.served, sizeof h.served);
    if (served != want.served) return bad(fmt("saved by '%s', not '%s'", served.c_str(), want.served.c_str()));
    const std::string lineage = str_of(h.lineage, sizeof h.lineage);
    if (lineage != want.lineage)
        return bad(fmt("other weights (lineage %s, this engine %s)", lineage.c_str(), want.lineage.c_str()));
    if (h.layout_hash != want.layout_hash() || h.entry_bytes != want.entry_bytes ||
        h.block_tokens != want.block_tokens || h.snapshot_bytes != want.snapshot_bytes) {
        const std::string was = str_of(h.layout, sizeof h.layout);
        return bad(fmt("another KV layout (entry %lld bytes, block %lld, snapshot %lld; this engine "
                       "%lld, %lld, %lld)%s%s", (long long)h.entry_bytes, (long long)h.block_tokens,
                       (long long)h.snapshot_bytes, (long long)want.entry_bytes,
                       (long long)want.block_tokens, (long long)want.snapshot_bytes,
                       was == want.layout ? "" : ": saved '", was == want.layout ? "" : (was + "'").c_str()));
    }
    if (h.index_off < kHeaderBytes || h.index_off + h.index_bytes > f->file_bytes_ ||
        h.index_bytes > (1ull << 34))
        return bad("the index lies outside the file (a torn write)");
    lap(&f->times_.header_ms);
    std::vector<char> index((size_t)h.index_bytes);
    if (!f->get_at(index.data(), h.index_bytes, h.index_off))
        return bad("the index cannot be read");
    if (kvsave_sum(index.data(), index.size()) != h.index_sum) return bad("the index's checksum does not match");
    lap(&f->times_.index_ms);
    const uint64_t data_end = h.index_off;
    size_t at = 0;
    for (uint64_t i = 0; i < h.n_entries; ++i) {
        EntryRec r {};
        if (at + sizeof r > index.size()) return bad("the index is short");
        std::memcpy(&r, index.data() + at, sizeof r);
        at += sizeof r;
        if ((int64_t)r.n_tokens != want.block_tokens || at + r.n_tokens * 4ull > index.size())
            return bad("an entry's token count does not match");
        if ((int64_t)r.bytes != want.entry_bytes || r.off < kHeaderBytes || r.off % kAlign != 0 ||
            r.off + up(r.bytes) > data_end)
            return bad("an entry's record lies outside the data");
        SavedEntryMeta e;
        e.key = BlockHash{ r.hi, r.lo };
        e.parent = BlockHash{ r.phi, r.plo };
        e.age_ns = r.age_ns;
        e.depth = r.depth;
        e.off = r.off; e.bytes = r.bytes; e.sum = r.sum;
        e.tokens.resize(r.n_tokens);
        std::memcpy(e.tokens.data(), index.data() + at, r.n_tokens * 4ull);
        at += r.n_tokens * 4ull;
        entries->push_back(std::move(e));
    }
    for (uint64_t i = 0; i < h.n_snaps; ++i) {
        SnapRec r {};
        if (at + sizeof r > index.size()) return bad("the index is short");
        std::memcpy(&r, index.data() + at, sizeof r);
        at += sizeof r;
        if ((int64_t)r.bytes != want.snapshot_bytes || r.off < kHeaderBytes || r.off % kAlign != 0 ||
            r.off + up(r.bytes) > data_end || r.pos <= 0)
            return bad("a snapshot's record lies outside the data");
        SavedSnapMeta s;
        s.key = BlockHash{ r.hi, r.lo };
        s.pos = r.pos;
        s.age_ns = r.age_ns;
        s.off = r.off; s.bytes = r.bytes; s.sum = r.sum;
        snaps->push_back(s);
    }
    /* Records an earlier reader loaded are holes now (release() below): that process ended without
     * writing a save of its own (killed, or its save was cut), and this save is what is left of
     * the one it adopted. A record with a hole is gone, and so is every entry below it on its
     * chain (a hit needs the whole chain): they are left out here, so what remains is adopted for
     * what it is and never taken for the complete save (audit 2026-11-16 §3.1). */
    lap(&f->times_.parse_ms);
    std::vector<std::pair<uint64_t, uint64_t>> data;
    bool known = false;
    if (f->shm_) {
        if (f->chunks_) known = f->chunks_->data_extents(&data);
        else if (f->fd_ >= 0) known = fd_extents(f->fd_, 0, f->file_bytes_, &data);
    }
    /* Every page of the record [off, off + up(n)) is in one data range (ranges are merged). */
    auto holds = [&](uint64_t off, uint64_t n) {
        if (!known) return true;
        const uint64_t end = std::min(off + up(n), f->file_bytes_);
        auto it = std::upper_bound(data.begin(), data.end(), off,
                                   [](uint64_t o, const std::pair<uint64_t, uint64_t>& r) { return o < r.first; });
        if (it == data.begin()) return false;
        --it;
        return it->first <= off && it->second >= end;
    };
    if (known) {
        std::unordered_set<BlockHash, BlockHashHash> gone;
        std::vector<SavedEntryMeta> kept;
        for (SavedEntryMeta& e : *entries) {
            if ((e.parent.valid() && gone.count(e.parent)) || !holds(e.off, e.bytes)) {
                gone.insert(e.key);
                ++f->consumed_entries_;
                continue;
            }
            kept.push_back(std::move(e));
        }
        *entries = std::move(kept);
        std::vector<SavedSnapMeta> skept;
        for (SavedSnapMeta& q : *snaps) {
            if (!holds(q.off, q.bytes)) { ++f->consumed_snaps_; continue; }
            skept.push_back(q);
        }
        *snaps = std::move(skept);
    }
    lap(&f->times_.holes_ms);
    f->created_ns_ = h.created_unix_ns;
    if (!f->shm_ && f->linked_) f->dfd_ = ::open(f->path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    return f;
}

bool SavedFile::read(uint64_t off, uint64_t bytes, uint64_t sum, void* dst, std::string* why) {
    bool ok = false;
    if (dfd_ >= 0 && off % kAlign == 0) {
        if (!bounce_) {
            void* p = nullptr;
            if (posix_memalign(&p, kAlign, kStaging) == 0) { bounce_ = (char*)p; bounce_cap_ = kStaging; }
        }
        if (bounce_) {
            /* Checksummed piece by piece off the bounce buffer, still in cache from the copy
             * (pieces are bounce_cap_, a multiple of 32, but the last). */
            KvSum ks;
            ok = true;
            for (uint64_t done = 0; done < bytes && ok;) {
                const uint64_t n = std::min(bounce_cap_, up(bytes - done));
                ok = pread_all(dfd_, bounce_, n, off + done);
                if (ok) {
                    const uint64_t c = std::min(n, bytes - done);
                    std::memcpy((char*)dst + done, bounce_, c);
                    ks.update(bounce_, c);
                }
                done += n;
            }
            if (!ok) { ::close(dfd_); dfd_ = -1; }   /* O_DIRECT refused after all: buffered */
            else if (ks.finish() != sum) {
                if (why) *why = fmt("%s: the record at %llu does not match its checksum", path_.c_str(),
                                    (unsigned long long)off);
                return false;
            } else return true;
        }
    }
    if (!ok) ok = get_at(dst, bytes, off);
    if (!ok) {
        if (why) *why = fmt("%s: a short read at %llu", path_.c_str(), (unsigned long long)off);
        return false;
    }
    if (kvsave_sum(dst, bytes) != sum) {
        if (why) *why = fmt("%s: the record at %llu does not match its checksum", path_.c_str(),
                            (unsigned long long)off);
        return false;
    }
    return true;
}

/* Appends fd's data ranges in [0, len) to `out`, shifted by `base`, merging with the last range when
 * they touch. One pass: SEEK_DATA from where the last range ended, SEEK_HOLE from where it starts.
 * False: the file system cannot tell (the caller counts everything as data). */
static bool fd_extents(int fd, uint64_t base, uint64_t len, std::vector<std::pair<uint64_t, uint64_t>>* out) {
    for (uint64_t at = 0; at < len;) {
        const off_t d = ::lseek(fd, (off_t)at, SEEK_DATA);
        if (d < 0) return errno == ENXIO;      /* ENXIO: nothing but a hole to the end */
        if ((uint64_t)d >= len) break;
        off_t h = ::lseek(fd, d, SEEK_HOLE);
        if (h < 0) return false;
        const uint64_t a = base + (uint64_t)d, b = base + std::min((uint64_t)h, len);
        if (!out->empty() && out->back().second >= a) out->back().second = std::max(out->back().second, b);
        else out->push_back({ a, b });
        at = (uint64_t)h;
    }
    return true;
}

bool ChunkList::data_extents(std::vector<std::pair<uint64_t, uint64_t>>* out) const {
    out->clear();
    for (size_t k = 0; k < fds_.size(); ++k)
        if (!fd_extents(fds_[k], (uint64_t)k * bytes_, bytes_, out)) return false;
    return true;
}

void SavedFile::release(uint64_t off, uint64_t bytes) {
    if (chunks_) { chunks_->punch(off, up(bytes)); return; }
    if (!shm_ || fd_ < 0) return;
    (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)off, (off_t)up(bytes));
}

void SavedFile::unlink_now() {
    if (!linked_) return;
    ::unlink(path_.c_str());
    linked_ = false;
}

/* ------------------------------------------------------------------ directories */

std::vector<std::string> kvsave_files(const std::string& dir, const std::string& served) {
    std::vector<std::pair<uint64_t, std::string>> found;
    if (dir.empty()) return {};
    const std::string prefix = kvsave_prefix(served);
    DIR* d = ::opendir(dir.c_str());
    if (!d) return {};
    while (const dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        uint64_t pid = 0, ns = 0;
        if (!parse_name(name, prefix.size(), kExt, &pid, &ns)) continue;
        found.push_back({ ns, dir + "/" + name });
    }
    ::closedir(d);
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::string> out;
    for (auto& f : found) out.push_back(std::move(f.second));
    return out;
}

int kvsave_prune(const std::string& dir, int64_t max_age_s, int64_t* bytes) {
    if (dir.empty()) return 0;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    const time_t now = ::time(nullptr);
    int n = 0;
    while (const dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        const bool tmp = ends_with(name, kTmpExt);
        if (!tmp && !ends_with(name, kExt)) continue;
        uint64_t pid = 0, ns = 0;
        if (!parse_tail(name, tmp ? kTmpExt : kExt, &pid, &ns)) continue;
        const std::string path = dir + "/" + name;
        struct stat st {};
        if (::stat(path.c_str(), &st) != 0) continue;
        const int64_t age = (int64_t)(now - st.st_mtime);
        bool go = false;
        if (tmp) {
            /* A writer that is gone (or one stuck for an hour) left it half written. */
            const bool alive = pid > 0 && (::kill((pid_t)pid, 0) == 0 || errno == EPERM);
            go = !alive || age > 3600;
        } else {
            go = max_age_s > 0 && age > max_age_s;
        }
        if (!go) continue;
        if (::unlink(path.c_str()) == 0) {
            ++n;
            if (bytes) *bytes += (int64_t)st.st_blocks * 512;
            RAD_INFO("kv save: removed %s (%s, %lld s old)", path.c_str(),
                     tmp ? "a save its writer never finished" : "older than --mem-kv-save-max-age-s",
                     (long long)age);
        }
    }
    ::closedir(d);
    return n;
}

int64_t kvsave_dir_bytes(const std::string& dir) {
    if (dir.empty()) return 0;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    int64_t sum = 0;
    while (const dirent* e = ::readdir(d)) {
        const std::string name = e->d_name;
        if (!ends_with(name, kExt) && !ends_with(name, kTmpExt)) continue;
        struct stat st {};
        if (::stat((dir + "/" + name).c_str(), &st) == 0) sum += (int64_t)st.st_blocks * 512;
    }
    ::closedir(d);
    return sum;
}

/* ------------------------------------------------------------------ SavedKv */

int32_t SavedKv::add_file(std::unique_ptr<SavedFile> f) {
    files_.push_back(std::move(f));
    return (int32_t)files_.size() - 1;
}

void SavedKv::add_entry(const BlockHash& key, const Ref& r) {
    entries_[key] = r;
    held_entries_.store((int64_t)entries_.size());
}

void SavedKv::add_snap(const BlockHash& key, const Snap& s) {
    snaps_[key] = s;
    held_snaps_.store((int64_t)snaps_.size());
}

bool SavedKv::entry(const BlockHash& key, Ref* out) const {
    auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    if (out) *out = it->second;
    return true;
}

bool SavedKv::snap(const BlockHash& key, Snap* out) const {
    auto it = snaps_.find(key);
    if (it == snaps_.end()) return false;
    if (out) *out = it->second;
    return true;
}

bool SavedKv::read(const Ref& r, void* dst, std::string* why) {
    if (r.file < 0 || (size_t)r.file >= files_.size() || !files_[(size_t)r.file]) {
        if (why) *why = "the save file is gone";
        return false;
    }
    return files_[(size_t)r.file]->read(r.off, r.bytes, r.sum, dst, why);
}

void SavedKv::release_entry(const BlockHash& key) {
    auto it = entries_.find(key);
    if (it == entries_.end()) return;
    const Ref r = it->second;
    entries_.erase(it);
    held_entries_.store((int64_t)entries_.size());
    if (r.file >= 0 && (size_t)r.file < files_.size() && files_[(size_t)r.file])
        files_[(size_t)r.file]->release(r.off, r.bytes);
}

void SavedKv::release_snap(const BlockHash& key) {
    auto it = snaps_.find(key);
    if (it == snaps_.end()) return;
    const Ref r = it->second.ref;
    snaps_.erase(it);
    held_snaps_.store((int64_t)snaps_.size());
    if (r.file >= 0 && (size_t)r.file < files_.size() && files_[(size_t)r.file])
        files_[(size_t)r.file]->release(r.off, r.bytes);
}

int64_t SavedKv::expire_snaps(uint64_t cutoff_ns) {
    std::vector<BlockHash> keys;
    for (const auto& kv : snaps_)
        if (kv.second.used_ns < cutoff_ns) keys.push_back(kv.first);
    for (const BlockHash& k : keys) release_snap(k);
    return (int64_t)keys.size();
}

int64_t SavedKv::bytes_held() const {
    int64_t b = 0;
    for (const auto& kv : entries_) b += (int64_t)kv.second.bytes;
    for (const auto& kv : snaps_) b += (int64_t)kv.second.ref.bytes;
    return b;
}

nlohmann::ordered_json SavedKv::report() const {
    const Stats s = stats();
    nlohmann::ordered_json j;
    j["adopted"] = { { "conversations", s.adopted_conversations }, { "entries", s.adopted_entries },
                     { "snapshots", s.adopted_snaps }, { "bytes", s.adopted_bytes },
                     { "from", s.adopted_from }, { "tier", s.adopted_tier },
                     { "saved_age_s", s.saved_age_s }, { "ms", s.adopt_ms } };
    j["held"] = { { "entries", held_entries_.load() }, { "snapshots", held_snaps_.load() } };
    j["restored"] = { { "requests", s.requests_restored }, { "entries", s.loaded_entries },
                      { "bytes", s.loaded_bytes }, { "snapshots", s.loaded_snaps },
                      { "snapshot_bytes", s.loaded_snap_bytes }, { "calls", s.load_calls },
                      { "ms_total", s.load_ms } };
    j["corrupt"] = { { "entries", s.corrupt_entries }, { "snapshots", s.corrupt_snaps } };
    j["load_refused"] = s.load_refused;
    j["files_rejected"] = s.rejected_files;
    j["files_pruned"] = s.pruned_files;
    j["pruned_bytes"] = s.pruned_bytes;
    j["last_error"] = s.last_error;
    return j;
}

}  /* namespace rad::mp */
