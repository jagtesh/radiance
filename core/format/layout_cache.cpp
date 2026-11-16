/* layout_cache.cpp -- see layout_cache.h. */
#include "layout_cache.h"

#include "../rad_internal.h"

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace {

constexpr char     kMagic[8] = { 'R', 'A', 'D', 'L', 'A', 'Y', 'C', '1' };
constexpr uint32_t kVersion = 2;   /* 2: the header names the lineage */
constexpr int64_t  kPage = 4096;
constexpr int64_t  kSample = 4096;
constexpr long     kTmpfsMagic = 0x01021994;
constexpr char     kPrefix[] = "layout-";
constexpr char     kSuffix[] = ".rlc";

/* All integers host-endian: the file is made by and for this machine's engine. */
struct Header {
    char     magic[8];
    uint32_t version;
    uint32_t n_entries;
    uint64_t file_bytes;
    char     key[24];      /* the 16 hex digits and a NUL */
    char     lineage[24];  /* layout_cache_lineage: the key without the code; "" for none */
};
struct Slot {
    uint64_t off, bytes;
    uint64_t ident;        /* FNV of the entry's name, rank and form */
    uint64_t sample;       /* FNV of its first and last kSample bytes */
};

std::string errno_text() { return std::strerror(errno); }

uint64_t fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
uint64_t fnv_str(const std::string& s, uint64_t h) {
    h = fnv(s.data(), s.size(), h);
    return fnv("\0", 1, h);
}
uint64_t fnv_i64(int64_t v, uint64_t h) { return fnv(&v, sizeof v, h); }

/* A file's identity: real path, size, mtime. */
bool fnv_file(const std::string& path, uint64_t* h) {
    char real[PATH_MAX];
    struct stat st{};
    if (!::realpath(path.c_str(), real) || ::stat(real, &st) != 0) return false;
    *h = fnv_str(real, *h);
    *h = fnv_i64((int64_t)st.st_size, *h);
    *h = fnv_i64((int64_t)st.st_mtim.tv_sec, *h);
    *h = fnv_i64((int64_t)st.st_mtim.tv_nsec, *h);
    return true;
}

uint64_t ident_of(const LayoutCacheEntry& e) {
    uint64_t h = fnv_str(e.name, 0xcbf29ce484222325ull);
    h = fnv_i64(e.rank, h);
    return fnv_str(e.form, h);
}

uint64_t sample_of(const uint8_t* p, int64_t n) {
    const int64_t head = std::min(n, kSample), tail = std::min(n - head, kSample);
    uint64_t h = fnv(p, (size_t)head);
    return tail ? fnv(p + n - tail, (size_t)tail, h) : h;
}

/* sample_of for an entry whose first `head` and last `tail` bytes lie end to end in `p`. */
uint64_t sample_of_parts(const uint8_t* p, int64_t head, int64_t tail) {
    const uint64_t h = fnv(p, (size_t)head);
    return tail ? fnv(p + head, (size_t)tail, h) : h;
}

int64_t align_page(int64_t n) { return (n + kPage - 1) / kPage * kPage; }

/* Where each entry goes: after the header and the table, a page boundary each. */
int64_t plan(const std::vector<LayoutCacheEntry>& entries, std::vector<int64_t>* offs) {
    int64_t at = align_page((int64_t)sizeof(Header) + (int64_t)(entries.size() * sizeof(Slot)));
    offs->clear();
    for (const LayoutCacheEntry& e : entries) {
        offs->push_back(at);
        at += align_page(e.bytes);
    }
    return at;
}

bool is_cache_file(const char* name) {
    const size_t n = std::strlen(name), p = sizeof kPrefix - 1, s = sizeof kSuffix - 1;
    return n > p + s && !std::strncmp(name, kPrefix, p) && !std::strcmp(name + n - s, kSuffix);
}

/* `name` is a fill's temporary whose writer no longer exists. */
bool is_dead_temporary(const char* name) {
    if (std::strncmp(name, kPrefix, sizeof kPrefix - 1) != 0) return false;
    const char* t = std::strstr(name, ".rlc.tmp.");
    if (!t) return false;
    const long pid = std::strtol(t + 9, nullptr, 10);
    return pid > 0 && ::kill((pid_t)pid, 0) != 0 && errno == ESRCH;
}

int64_t mem_available() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return kb < 0 ? -1 : (int64_t)kb * 1024;
}

bool pwrite_all(int fd, const void* p, int64_t n, int64_t off) {
    const uint8_t* b = (const uint8_t*)p;
    while (n > 0) {
        const ssize_t r = ::pwrite(fd, b, (size_t)n, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        b += r;
        off += r;
        n -= r;
    }
    return true;
}

}  // namespace

int64_t layout_cache_default_ram_cap() {
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    long long kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::sscanf(line, "MemTotal: %lld kB", &kb) == 1) break;
    std::fclose(f);
    return (int64_t)kb * 1024 / 4;
}

std::string layout_cache_lineage(const std::string& container_path, int tp,
                                 const std::vector<LayoutCacheEntry>& entries) {
    uint64_t h = fnv("lineage", 7);
    if (!fnv_file(container_path, &h)) return "";
    h = fnv_i64(tp, h);
    h = fnv_i64((int64_t)entries.size(), h);
    for (const LayoutCacheEntry& e : entries) {
        h = fnv_i64((int64_t)ident_of(e), h);
        h = fnv_i64(e.bytes, h);
    }
    return fmt("%016llx", (unsigned long long)h);
}

std::string layout_cache_key(const std::string& container_path,
                             const std::vector<std::string>& code, int tp,
                             const std::vector<LayoutCacheEntry>& entries) {
    uint64_t h = fnv(kMagic, sizeof kMagic);
    h = fnv_i64(kVersion, h);
    if (!fnv_file(container_path, &h)) return "";
    for (const std::string& c : code)
        if (!fnv_file(c, &h)) return "";
    h = fnv_i64(tp, h);
    h = fnv_i64((int64_t)entries.size(), h);
    for (const LayoutCacheEntry& e : entries) {
        h = fnv_i64((int64_t)ident_of(e), h);
        h = fnv_i64(e.bytes, h);
    }
    return fmt("%016llx", (unsigned long long)h);
}

LayoutCache::~LayoutCache() { discard(); }

void LayoutCache::discard() {
    if (map_) ::munmap(map_, (size_t)file_bytes_);
    map_ = nullptr;
    if (fd_ >= 0) ::close(fd_);
    if (direct_fd_ >= 0) ::close(direct_fd_);
    fd_ = direct_fd_ = -1;
    filling_ = false;
    if (!tmp_.empty()) ::unlink(tmp_.c_str());
    tmp_.clear();
    if (budget_fd_ >= 0) ::close(budget_fd_);
    budget_fd_ = -1;
}

bool LayoutCache::open(const std::string& dir, const std::string& key,
                       const std::vector<LayoutCacheEntry>& entries, std::string* why, int64_t shared_cap) {
    discard();
    if (shared_cap > 0) {
        budget_fd_ = ::open((dir + "/.budget.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (budget_fd_ < 0 || ::flock(budget_fd_, LOCK_SH | LOCK_NB) != 0) {
            *why = "bounded cache is being filled or unavailable"; discard(); return false;
        }
    }
    path_ = dir + "/" + kPrefix + key + kSuffix;
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        *why = errno == ENOENT ? "no file for this model yet" : fmt("open: %s", errno_text().c_str());
        return false;
    }
    std::vector<int64_t> offs;
    const int64_t want = plan(entries, &offs);
    struct stat st{};
    Header h{};
    std::vector<Slot> slots(entries.size());
    const bool read_ok =
        ::fstat(fd, &st) == 0 && st.st_size == want && (shared_cap <= 0 || st.st_size <= shared_cap) &&
        ::pread(fd, &h, sizeof h, 0) == (ssize_t)sizeof h &&
        ::pread(fd, slots.data(), slots.size() * sizeof(Slot), sizeof h) ==
            (ssize_t)(slots.size() * sizeof(Slot));
    bool ok = read_ok && !std::memcmp(h.magic, kMagic, sizeof kMagic) && h.version == kVersion &&
              h.n_entries == entries.size() && (int64_t)h.file_bytes == want &&
              !std::strncmp(h.key, key.c_str(), sizeof h.key);
    for (size_t i = 0; ok && i < entries.size(); ++i)
        ok = (int64_t)slots[i].off == offs[i] && (int64_t)slots[i].bytes == entries[i].bytes &&
             slots[i].ident == ident_of(entries[i]);
    if (!ok) {
        *why = "the file there is not this model's stored weights";
        ::close(fd);
        return false;
    }
    struct statfs sf{};
    const bool tmpfs = ::fstatfs(fd, &sf) == 0 && (long)sf.f_type == kTmpfsMagic;
    void* m = tmpfs ? ::mmap(nullptr, (size_t)want, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    /* Each entry against its sample: the mapping's pages, or two short reads. */
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < entries.size(); ++i) {
        const int64_t n = entries[i].bytes;
        uint64_t got = 0;
        if (m != MAP_FAILED) {
            got = sample_of((const uint8_t*)m + offs[i], n);
        } else {
            const int64_t head = std::min(n, kSample), tail = std::min(n - head, kSample);
            buf.resize((size_t)(head + tail));
            if (::pread(fd, buf.data(), (size_t)head, (off_t)offs[i]) != (ssize_t)head ||
                ::pread(fd, buf.data() + head, (size_t)tail, (off_t)(offs[i] + n - tail)) !=
                    (ssize_t)tail)
                got = ~slots[i].sample;
            else
                got = sample_of_parts(buf.data(), head, tail);
        }
        if (got != slots[i].sample) {
            *why = fmt("'%s' in the file does not match its recorded sample", entries[i].name.c_str());
            if (m != MAP_FAILED) ::munmap(m, (size_t)want);
            ::close(fd);
            return false;
        }
    }
    if (m == MAP_FAILED) direct_fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    /* A hit is a use: eviction is by modification time. */
    ::futimens(fd, nullptr);
    fd_ = fd;
    map_ = m == MAP_FAILED ? nullptr : (uint8_t*)m;
    file_bytes_ = want;
    offs_ = std::move(offs);
    return true;
}

bool LayoutCache::read(size_t i, int64_t off, uint8_t* dst, int64_t n, bool direct) const {
    const bool d = direct && direct_fd_ >= 0;
    /* Entries start on a page and are padded to one, so the rounded read stays in the entry. */
    const int64_t want = d ? align_page(n) : n;
    for (int64_t got = 0; got < n;) {
        const ssize_t r = ::pread(d ? direct_fd_ : fd_, dst + got, (size_t)(want - got),
                                  (off_t)(offs_[i] + off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += r;
    }
    return true;
}

bool LayoutCache::begin(const std::string& dir, const std::string& key,
                        const std::vector<LayoutCacheEntry>& entries, int64_t max_bytes,
                        std::string* why, const std::string& lineage) {
    discard();
    lineage_ = lineage;
    superseded_.clear();
    const int64_t need = plan(entries, &offs_);
    if (max_bytes > 0 && need > max_bytes) {
        *why = fmt("its %s is over the cache's %s cap", humanb(need).c_str(), humanb(max_bytes).c_str());
        return false;
    }
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        *why = fmt("mkdir %s: %s", dir.c_str(), errno_text().c_str());
        return false;
    }
    if (max_bytes > 0) {
        budget_fd_ = ::open((dir + "/.budget.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        if (budget_fd_ < 0 || ::flock(budget_fd_, LOCK_EX | LOCK_NB) != 0) {
            *why = "bounded cache is in use; building without persistence"; discard(); return false;
        }
    }
    path_ = dir + "/" + kPrefix + key + kSuffix;

    if (max_bytes > 0 && ::unlink(path_.c_str()) != 0 && errno != ENOENT) {
        *why = "cannot remove the previous bounded-cache entry"; discard(); return false;
    }
    /* What is there: other models' files, oldest use first, and dead fills' temporaries. */
    struct Old { std::string path; int64_t bytes; timespec used; };
    std::vector<Old> old;
    int64_t held = 0;
    if (DIR* d = ::opendir(dir.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            const std::string p = dir + "/" + e->d_name;
            if (is_dead_temporary(e->d_name)) { ::unlink(p.c_str()); continue; }
            struct stat st{};
            if (!is_cache_file(e->d_name) || p == path_ || ::stat(p.c_str(), &st) != 0) continue;
            /* A file this engine can never read (an older format) is deleted now; one of the
             * same lineage (this model and weights, an earlier build of the code) is deleted
             * once this fill is published, since no load of this build will ever hit it. */
            Header oh{};
            const int ofd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
            const bool hdr = ofd >= 0 && ::pread(ofd, &oh, sizeof oh, 0) == (ssize_t)sizeof oh &&
                             !std::memcmp(oh.magic, kMagic, sizeof kMagic);
            if (ofd >= 0) ::close(ofd);
            if (hdr && oh.version != kVersion) {
                RAD_INFO("layout cache: %s (%s) deleted: written by an older engine (format %u)",
                         p.c_str(), humanb((int64_t)st.st_size).c_str(), oh.version);
                ::unlink(p.c_str());
                continue;
            }
            if (hdr && !lineage_.empty() && !std::strncmp(oh.lineage, lineage_.c_str(), sizeof oh.lineage))
                superseded_.push_back(p);
            old.push_back({ p, (int64_t)st.st_size, st.st_mtim });
            held += st.st_size;
        }
        ::closedir(d);
    }
    std::sort(old.begin(), old.end(), [](const Old& a, const Old& b) {
        return a.used.tv_sec != b.used.tv_sec ? a.used.tv_sec < b.used.tv_sec
                                              : a.used.tv_nsec < b.used.tv_nsec;
    });
    struct statvfs vf{};
    struct statfs sf{};
    const bool tmpfs = ::statfs(dir.c_str(), &sf) == 0 && (long)sf.f_type == kTmpfsMagic;
    const int64_t margin = tmpfs ? 0 : kLayoutCacheDiskFree;
    int64_t space = ::statvfs(dir.c_str(), &vf) == 0 ? (int64_t)vf.f_bavail * (int64_t)vf.f_frsize
                                                     : INT64_MAX - need - margin;
    /* Oldest first, while the cap or the filesystem needs the room. Space a deletion frees is
     * counted here: a filesystem may report it late. */
    for (size_t i = 0; i < old.size(); ++i) {
        const bool over_cap = max_bytes > 0 && held + need > max_bytes;
        const bool no_room = space < need + margin;
        if (!over_cap && !no_room) break;
        RAD_INFO("layout cache: %s (%s, the least recently used) deleted: %s", old[i].path.c_str(),
                 humanb(old[i].bytes).c_str(),
                 over_cap ? fmt("the cap is %s", humanb(max_bytes).c_str()).c_str()
                          : fmt("%s has %s free", dir.c_str(), humanb(space).c_str()).c_str());
        if (::unlink(old[i].path.c_str()) != 0) {
            *why = "cannot evict a cache entry"; discard(); return false;
        }
        held -= old[i].bytes;
        space += old[i].bytes;
    }
    if (space < need + margin) {
        *why = tmpfs ? fmt("%s has %s free and the file needs %s", dir.c_str(),
                           humanb(space).c_str(), humanb(need).c_str())
                     : fmt("%s has %s free, and the file's %s would leave less than the %s a "
                           "cache keeps free", dir.c_str(), humanb(space).c_str(),
                           humanb(need).c_str(), humanb(margin).c_str());
        return false;
    }
    /* A tmpfs is memory: the machine must have the file's size twice over to spare. */
    const int64_t avail = tmpfs ? mem_available() : -1;
    if (avail >= 0 && avail < 2 * need) {
        *why = fmt("the machine has %s of memory available and the file would take %s of it",
                   humanb(avail).c_str(), humanb(need).c_str());
        return false;
    }

    tmp_ = fmt("%s.tmp.%ld", path_.c_str(), (long)::getpid());
    fd_ = ::open(tmp_.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd_ < 0) {
        *why = fmt("create %s: %s", tmp_.c_str(), errno_text().c_str());
        tmp_.clear();
        return false;
    }
    filling_ = true;
    key_ = key;
    file_bytes_ = need;
    sizes_.clear();
    idents_.clear();
    for (const LayoutCacheEntry& e : entries) {
        sizes_.push_back(e.bytes);
        idents_.push_back(ident_of(e));
    }
    samples_.assign(entries.size(), 0);
    put_ = 0;
    failed_ = false;
    return true;
}

void LayoutCache::put(size_t i, const uint8_t* src) {
    if (failed_) return;
    if (!pwrite_all(fd_, src, sizes_[i], offs_[i])) {
        failed_ = true;
        return;
    }
    samples_[i] = sample_of(src, sizes_[i]);
    ++put_;
}

bool LayoutCache::commit(std::string* why) {
    bool ok = !failed_ && put_ == (int64_t)sizes_.size();
    if (!ok) *why = failed_ ? "a write to it failed" : "not every weight was stored";
    if (ok) {
        Header h{};
        std::memcpy(h.magic, kMagic, sizeof kMagic);
        h.version = kVersion;
        h.n_entries = (uint32_t)sizes_.size();
        h.file_bytes = (uint64_t)file_bytes_;
        std::snprintf(h.key, sizeof h.key, "%s", key_.c_str());
        std::snprintf(h.lineage, sizeof h.lineage, "%s", lineage_.c_str());
        std::vector<Slot> slots(sizes_.size());
        for (size_t i = 0; i < slots.size(); ++i)
            slots[i] = { (uint64_t)offs_[i], (uint64_t)sizes_[i], idents_[i], samples_[i] };
        struct statfs sf{};
        const bool tmpfs = ::fstatfs(fd_, &sf) == 0 && (long)sf.f_type == kTmpfsMagic;
        /* The last entry may end short of its page; the file is its planned length regardless. */
        ok = ::ftruncate(fd_, (off_t)file_bytes_) == 0 &&
             pwrite_all(fd_, &h, sizeof h, 0) &&
             pwrite_all(fd_, slots.data(), (int64_t)(slots.size() * sizeof(Slot)), sizeof h) &&
             (tmpfs || ::fdatasync(fd_) == 0) && ::rename(tmp_.c_str(), path_.c_str()) == 0;
        if (!ok) *why = fmt("publishing it: %s", errno_text().c_str());
        else tmp_.clear();
        if (ok)
            for (const std::string& p : superseded_) {
                struct stat st{};
                if (::stat(p.c_str(), &st) != 0) continue;
                RAD_INFO("layout cache: %s (%s) deleted: an earlier build's file for this model, "
                         "replaced by %s", p.c_str(), humanb((int64_t)st.st_size).c_str(), path_.c_str());
                ::unlink(p.c_str());
            }
    }
    discard();
    return ok;
}

}  /* namespace rad */
