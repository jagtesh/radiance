/* table.cpp -- see table.h. */
#include "mempress/table.h"

namespace rad::mp {

uint64_t Table::add(Extent e) {
    std::lock_guard<std::mutex> lk(mu_);
    e.id = next_++;
    e.gen = 0;
    ext_[e.id] = e;
    return e.id;
}

bool Table::remove(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    return ext_.erase(id) > 0;
}

bool Table::get(uint64_t id, Extent* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end()) return false;
    if (out) *out = it->second;
    return true;
}

bool Table::set_state(uint64_t id, State s, uint32_t expect_gen, uint32_t* new_gen) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end() || it->second.gen != expect_gen) return false;
    it->second.state = s;
    ++it->second.gen;
    if (new_gen) *new_gen = it->second.gen;
    return true;
}

bool Table::update(uint64_t id, const std::function<void(Extent&)>& edit) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end()) return false;
    const State before = it->second.state;
    const uint32_t gen = it->second.gen;
    edit(it->second);
    it->second.id = id;                         /* an edit cannot rename or rewind an extent */
    it->second.gen = it->second.state != before ? gen + 1 : gen;
    return true;
}

bool Table::touch(uint64_t id, uint64_t now_ns) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end()) return false;
    if (now_ns > it->second.last_use_ns) it->second.last_use_ns = now_ns;
    return true;
}

bool Table::pin(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end()) return false;
    ++it->second.pins;
    return true;
}

bool Table::unpin(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = ext_.find(id);
    if (it == ext_.end() || it->second.pins == 0) return false;
    --it->second.pins;
    return true;
}

size_t Table::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ext_.size();
}

std::vector<Extent> Table::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Extent> v;
    v.reserve(ext_.size());
    for (const auto& kv : ext_) v.push_back(kv.second);
    return v;
}

std::vector<Extent> Table::parkable_extents() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Extent> v;
    for (const auto& kv : ext_) if (parkable(kv.second)) v.push_back(kv.second);
    return v;
}

ClassTotals Table::totals() const {
    std::lock_guard<std::mutex> lk(mu_);
    ClassTotals t;
    for (const auto& kv : ext_) {
        const Extent& e = kv.second;
        const int c = (int)e.cls;
        if (c < 0 || c >= 10) continue;
        t.vram[c] += e.vram_bytes;
        t.host[c] += e.host_bytes;
        if (parkable(e)) t.parkable_vram[c] += e.vram_bytes;
    }
    return t;
}

int64_t Table::vram_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const auto& kv : ext_) n += kv.second.vram_bytes;
    return n;
}

}  /* namespace rad::mp */
