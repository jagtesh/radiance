/* Write the worker's opaque boundary into the private job directory the manager supplied.
 * Only the manager publishes its containing revision. Never overwrite an earlier checkpoint. */
#pragma once
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <span>
#include <string>
#include <unistd.h>

namespace rad::gen {
inline bool write_experiment_checkpoint(const std::string& path, std::span<const uint8_t> bytes,
                                        std::string& error) {
    constexpr char name[] = "checkpoint.bin";
    const auto slash = path.rfind('/');
    if (bytes.empty() || path.empty() || path.front() != '/' || path.find('\0') != std::string::npos ||
        path.substr(slash + 1) != name) {
        error = "invalid experiment checkpoint destination or empty boundary";
        return false;
    }
    const int dir = ::open(path.substr(0, slash).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (dir < 0) { error = "opening experiment job directory: " + std::string(std::strerror(errno)); return false; }
    const int fd = ::openat(dir, name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    int failure = fd < 0 ? errno : 0;
    if (fd >= 0) {
        while (!bytes.empty()) {
            const auto n = ::write(fd, bytes.data(), bytes.size());
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { failure = n < 0 ? errno : EIO; break; }
            bytes = bytes.subspan(size_t(n));
        }
        if (!failure && ::fsync(fd)) failure = errno;
        if (::close(fd) && !failure) failure = errno;
        if (!failure && ::fsync(dir)) failure = errno;
        if (failure) (void)::unlinkat(dir, name, 0);
    }
    ::close(dir);
    if (failure) error = "saving experiment checkpoint: " + std::string(std::strerror(failure));
    return !failure;
}
} // namespace rad::gen
