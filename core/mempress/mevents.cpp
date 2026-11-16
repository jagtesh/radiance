/* mevents.cpp -- see mevents.h. */
#include "mempress/mevents.h"

#include "manager_protocol.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>

namespace rad::mp {

namespace {
using json = nlohmann::json;

json ext_json(const Extent& e) {
    return json{ { "id", e.id }, { "gen", e.gen }, { "cls", (int)e.cls }, { "state", (int)e.state },
                 { "tier", (int)e.tier }, { "vram_bytes", e.vram_bytes }, { "host_bytes", e.host_bytes },
                 { "last_use_ns", e.last_use_ns }, { "pins", e.pins }, { "clean", e.clean },
                 { "source", (int)e.source }, { "owner_sub", e.owner_sub }, { "slack", (int)e.slack },
                 { "weight", (int)e.weight }, { "depth", e.depth }, { "unit", e.unit },
                 { "last_restore_ns", e.last_restore_ns } };
}
}  /* namespace */

std::string mev_extents(const std::string& model, int in_flight, uint64_t last_active_ns, int64_t committed,
                        uint64_t engine_epoch, const std::vector<Extent>& extents) {
    json xs = json::array();
    for (const Extent& e : extents) xs.push_back(ext_json(e));
    return std::string(RAD_MANAGER_EVENT) + " " + RAD_MANAGER_EVENT_EXTENTS + " " +
           json{ { "model", model }, { "in_flight", in_flight }, { "last_active_ns", last_active_ns },
                 { "committed", committed }, { "engine_epoch", engine_epoch }, { "extents", xs } }.dump() + "\n";
}

std::string mline_claim(const std::string& id, int64_t bytes, const std::string& why, bool request_bound) {
    std::string w = why;
    for (char& c : w) if (c == '\n' || c == '\r') c = ' ';
    return std::string(request_bound ? RAD_MANAGER_CLAIM_REQUEST : RAD_MANAGER_CLAIM) + " " + id + " " + std::to_string((long long)bytes) + " " + w + "\n";
}

std::string mline_done(const std::string& id) { return std::string(RAD_MANAGER_DONE) + " " + id + "\n"; }

bool mparse_claim_answer(const std::string& line, ClaimAnswer* out) {
    char word[16] = {}, idb[64] = {};
    long long a = 0, b = 0, c = 0, d = 0;
    int pos = 0;
    ClaimAnswer r;
    if (std::sscanf(line.c_str(), "%15s", word) != 1) return false;
    if (!std::strcmp(word, RAD_MANAGER_GRANT)) {
        if (std::sscanf(line.c_str(), "%15s %63s %lld %lld %lld %lld %n", word, idb, &a, &b, &c, &d, &pos) < 6) return false;
        r.granted = true;
        r.bytes = a;
        r.rounds = (int)b;
        r.exits = (int)c;
        r.freed = d;
        r.why = pos > 0 && (size_t)pos <= line.size() ? line.substr((size_t)pos) : std::string("granted");
    } else if (!std::strcmp(word, RAD_MANAGER_REFUSE)) {
        if (std::sscanf(line.c_str(), "%15s %63s %lld %n", word, idb, &a, &pos) < 3) return false;
        r.shortfall = a;
        r.why = pos > 0 && (size_t)pos <= line.size() ? line.substr((size_t)pos) : std::string();
    } else {
        return false;
    }
    r.id = idb;
    while (!r.why.empty() && (r.why.back() == '\n' || r.why.back() == ' ')) r.why.pop_back();
    if (out) *out = std::move(r);
    return true;
}

bool mparse_pressure(const std::string& line, std::string* tier, std::string* level) {
    char word[16] = {}, t[32] = {}, l[32] = {};
    if (std::sscanf(line.c_str(), "%15s %31s %31s", word, t, l) != 3 || std::strcmp(word, RAD_MANAGER_PRESSURE)) return false;
    if (tier) *tier = t;
    if (level) *level = l;
    return true;
}

}  /* namespace rad::mp */
