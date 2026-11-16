/* calib.cpp -- see calib.h. */
#include "mempress/calib.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace rad::mp {
namespace {

constexpr int64_t kMiB = 1024 * 1024;
constexpr int64_t kGiB = 1024 * kMiB;
constexpr const char* kSourceKeys[kSources] = { "None", "HostStore", "SpillFile", "LayoutCache", "Container", "Rebuild" };

template <class T>
void take(const nlohmann::json& j, const char* key, T* out) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return;
    const T v = it->get<T>();
    if (v > 0) *out = v;            /* null, zero or negative: not measured, keep the default */
}

}  /* namespace */

const char* name(Level l) {
    switch (l) {
    case Level::None: return "none";
    case Level::Low: return "low";
    case Level::High: return "high";
    case Level::Critical: return "critical";
    }
    return "?";
}

Level level_from(const char* n) {
    const std::string s = n ? n : "";
    for (Level l : {Level::Low, Level::High, Level::Critical}) if (s == name(l)) return l;
    return Level::None;
}

const char* name(Tier t) {
    switch (t) {
    case Tier::Vram: return "vram";
    case Tier::HostPinned: return "host_pinned";
    case Tier::HostPageable: return "host_pageable";
    case Tier::Shm: return "shm";
    case Tier::Disk: return "disk";
    case Tier::None: return "none";
    }
    return "?";
}
const char* name(Class c) {
    switch (c) {
    case Class::Slack: return "slack";
    case Class::KvIdle: return "kv_idle";
    case Class::Cond: return "cond";
    case Class::Weights: return "weights";
    case Class::Working: return "working";
    }
    return "?";
}
const char* name(State s) {
    switch (s) {
    case State::Resident: return "resident";
    case State::Parking: return "parking";
    case State::ParkedHost: return "parked_host";
    case State::Spilling: return "spilling";
    case State::SpilledDisk: return "spilled_disk";
    case State::Restoring: return "restoring";
    case State::Dropped: return "dropped";
    case State::Absent: return "absent";
    }
    return "?";
}
const char* name(Source s) {
    const int i = (int)s;
    return i >= 0 && i < kSources ? kSourceKeys[i] : "?";
}

Calib defaults() {
    Calib c;
    c.h2d_bps = 10 * kGiB;
    c.d2h_bps = 10 * kGiB;
    c.file_to_vram_bps = (int64_t)(4.8 * kGiB);
    c.container_to_vram_bps = (int64_t)(4.8 * kGiB);
    c.disk_write_bps = 1 * kGiB;
    c.commit_us_per_gib = 1000;
    c.decommit_us_per_gib = 1000;
    c.map_call_us = 50;
    c.free_credit_ms = 200;
    c.restore_fixed_us[(int)Source::None] = 0;
    c.restore_fixed_us[(int)Source::HostStore] = 50;
    c.restore_fixed_us[(int)Source::SpillFile] = 2000;
    c.restore_fixed_us[(int)Source::LayoutCache] = 2000;
    c.restore_fixed_us[(int)Source::Container] = 2000;
    c.restore_fixed_us[(int)Source::Rebuild] = 10 * 1000 * 1000;   /* a LoRA delta rebuild, about 10 s */
    return c;
}

bool load(const std::string& path, Calib* out, std::string* err) {
    *out = defaults();
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot read " + path; return false; }
    std::stringstream s;
    s << f.rdbuf();
    const nlohmann::json j = nlohmann::json::parse(s.str(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) { if (err) *err = path + " is not a JSON object"; return false; }
    take(j, "h2d_bps", &out->h2d_bps);
    take(j, "d2h_bps", &out->d2h_bps);
    take(j, "file_to_vram_bps", &out->file_to_vram_bps);
    take(j, "container_to_vram_bps", &out->container_to_vram_bps);
    take(j, "disk_write_bps", &out->disk_write_bps);
    take(j, "commit_us_per_gib", &out->commit_us_per_gib);
    take(j, "decommit_us_per_gib", &out->decommit_us_per_gib);
    take(j, "map_call_us", &out->map_call_us);
    take(j, "free_credit_ms", &out->free_credit_ms);
    if (auto it = j.find("restore_fixed_us"); it != j.end() && it->is_object())
        for (int i = 0; i < kSources; ++i) take(*it, kSourceKeys[i], &out->restore_fixed_us[i]);
    if (auto it = j.find("measured_at"); it != j.end() && it->is_string()) out->measured_at = it->get<std::string>();
    return true;
}

bool save(const std::string& path, const Calib& c, std::string* err) {
    nlohmann::ordered_json j;
    j["schema"] = 1;
    j["measured_at"] = c.measured_at;
    j["h2d_bps"] = c.h2d_bps;
    j["d2h_bps"] = c.d2h_bps;
    j["file_to_vram_bps"] = c.file_to_vram_bps;
    j["container_to_vram_bps"] = c.container_to_vram_bps;
    j["disk_write_bps"] = c.disk_write_bps;
    j["commit_us_per_gib"] = c.commit_us_per_gib;
    j["decommit_us_per_gib"] = c.decommit_us_per_gib;
    j["map_call_us"] = c.map_call_us;
    j["free_credit_ms"] = c.free_credit_ms;
    for (int i = 0; i < kSources; ++i) j["restore_fixed_us"][kSourceKeys[i]] = c.restore_fixed_us[i];
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) { if (err) *err = "cannot write " + tmp; return false; }
        f << j.dump(2) << "\n";
        if (!f) { if (err) *err = "short write to " + tmp; return false; }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) { if (err) *err = "cannot rename " + tmp + ": " + ec.message(); std::filesystem::remove(tmp, ec); return false; }
    return true;
}

int64_t bandwidth(const Calib& c, Source s) {
    switch (s) {
    case Source::HostStore: return c.h2d_bps;
    case Source::SpillFile: return c.file_to_vram_bps;
    case Source::LayoutCache: return c.file_to_vram_bps;
    case Source::Container: return c.container_to_vram_bps;
    case Source::Rebuild: return c.container_to_vram_bps;
    case Source::None: return 0;
    }
    return 0;
}

double restore_s(const Calib& c, Source s, int64_t bytes) {
    const int64_t bw = bandwidth(c, s);
    const double fixed = c.restore_fixed_us[(int)s] / 1e6;
    if (s == Source::None || bytes <= 0) return fixed;
    return (bw > 0 ? (double)bytes / (double)bw : 0.0) + fixed + commit_s(c, bytes);
}

double park_s(const Calib& c, bool clean, int64_t bytes) {
    if (clean || bytes <= 0) return 0.0;
    return c.d2h_bps > 0 ? (double)bytes / (double)c.d2h_bps : 0.0;
}

double commit_s(const Calib& c, int64_t bytes, int calls) {
    return (c.commit_us_per_gib * (double)bytes / (double)kGiB + c.map_call_us * (calls > 0 ? calls : 1)) / 1e6;
}

}  /* namespace rad::mp */
