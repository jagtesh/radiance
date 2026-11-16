#include "weight_spill.h"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace rad::mp {
namespace {
struct BudgetLock {
    int fd = -1;
    explicit BudgetLock(const std::string& dir) {
        fd = ::open((dir + "/.budget.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd >= 0 && ::flock(fd, LOCK_EX) != 0) { ::close(fd); fd = -1; }
    }
    ~BudgetLock() { if (fd >= 0) ::close(fd); }
};
}
std::shared_ptr<WeightSpill> WeightSpill::reserve(const std::string& dir, int64_t bytes,
                                                int64_t cap, int64_t free_reserve,
                                                std::string* why) {
    if (dir.empty() || bytes <= 0 || bytes > cap) { *why = "parking spill exceeds its storage budget"; return {}; }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) { *why = ec.message(); return {}; }
    struct statfs sf{};
    if (::statfs(dir.c_str(), &sf) != 0 || (long)sf.f_type == 0x01021994) {
        *why = "parking disk fallback requires a disk filesystem"; return {};
    }
    BudgetLock lock(dir);
    if (lock.fd < 0) { *why = "cannot lock parking spill budget"; return {}; }
    int64_t held = 0;
    DIR* d = ::opendir(dir.c_str());
    if (!d) { *why = "cannot inspect parking spill budget"; return {}; }
    while (auto* e = ::readdir(d)) {
        if (std::strncmp(e->d_name, "park-", 5)) continue;
        const std::string path = dir + "/" + e->d_name;
        const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) { held = cap; break; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { held = cap; ::close(fd); break; }
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
            if (::unlink(path.c_str()) != 0) held = cap;
        } else if (errno == EWOULDBLOCK || errno == EAGAIN) {
            held = st.st_size > cap - held ? cap : held + st.st_size;
        } else held = cap;
        ::close(fd);
    }
    ::closedir(d);
    struct statvfs vf{};
    if (bytes > cap - held || ::statvfs(dir.c_str(), &vf) != 0 ||
        (uint64_t)vf.f_bavail * vf.f_frsize < (uint64_t)bytes + (uint64_t)free_reserve) {
        *why = "parking spill budget or disk free-space reserve exhausted"; return {};
    }
    static std::atomic<uint64_t> next{1};
    auto out = std::shared_ptr<WeightSpill>(new WeightSpill);
    out->dir_ = dir; out->bytes_ = bytes;
    out->path_ = dir + "/park-" + std::to_string(::getpid()) + "-" + std::to_string(next++);
    out->fd_ = ::open(out->path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_DIRECT, 0600);
    if (out->fd_ < 0 || ::flock(out->fd_, LOCK_EX | LOCK_NB) != 0 ||
        ::fallocate(out->fd_, 0, 0, bytes) != 0) {
        *why = std::strerror(errno);
        // Clean up under the lock already held; avoid recursively acquiring the budget lock.
        if (out->fd_ >= 0) { ::close(out->fd_); ::unlink(out->path_.c_str()); }
        out->fd_ = -1; out->path_.clear();
        return {};
    }
    return out;
}
WeightSpill::~WeightSpill() {
    if (path_.empty()) return;
    BudgetLock lock(dir_);
    if (fd_ >= 0) ::close(fd_);
    ::unlink(path_.c_str());
}
bool WeightSpill::write(const void* src, int64_t bytes, int64_t off) {
    if (off < 0 || bytes < 0 || off > bytes_ || bytes > bytes_ - off) return false;
    int64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd_, (const char*)src + done, bytes - done, off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += n;
    }
    return true;
}
bool WeightSpill::read(void* dst, int64_t bytes, int64_t off) const {
    if (off < 0 || bytes < 0 || off > bytes_ || bytes > bytes_ - off) return false;
    int64_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd_, (char*)dst + done, bytes - done, off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += n;
    }
    return true;
}
bool WeightSpill::seal() { return ::fdatasync(fd_) == 0; }
}
