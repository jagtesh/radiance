/* mevents.cpp -- see mevents.h. */
#include "mempress/mevents.h"

#include <nlohmann/json.hpp>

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
    return "EVENT extents " +
           json{ { "model", model }, { "in_flight", in_flight }, { "last_active_ns", last_active_ns },
                 { "committed", committed }, { "engine_epoch", engine_epoch }, { "extents", xs } }.dump() + "\n";
}

}  /* namespace rad::mp */
