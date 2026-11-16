#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace rad::mp {
// A transient parking copy, never a startup cache. The storage cap is enforced across processes
// by a directory lock; each live allocation holds a file lock. Orphan copies are reclaimed.
class WeightSpill {
public:
    static std::shared_ptr<WeightSpill> reserve(const std::string& dir, int64_t bytes,
                                               int64_t cap, int64_t free_reserve,
                                               std::string* why);
    ~WeightSpill();
    bool write(const void* src, int64_t bytes, int64_t off);
    bool read(void* dst, int64_t bytes, int64_t off) const;
    bool seal();
    int64_t bytes() const { return bytes_; }
private:
    int fd_ = -1;
    int64_t bytes_ = 0;
    std::string path_, dir_;
};
}
