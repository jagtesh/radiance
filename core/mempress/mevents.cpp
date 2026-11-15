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

std::string mev_plan(const std::string& demander, int64_t need, uint64_t now_ns, const std::vector<EngineView>& views,
                     const Plan& plan) {
    json vs = json::array();
    for (const EngineView& g : views)
        vs.push_back({ { "id", g.id }, { "model", g.model }, { "in_flight", g.in_flight },
                       { "claim_queued", g.claim_queued }, { "extents", g.extents.size() } });
    json items = json::array();
    for (const PlanItem& it : plan.items)
        items.push_back({ { "engine", it.engine }, { "extent", it.extent }, { "cls", (int)it.cls },
                          { "rung", (int)it.rung }, { "bytes", it.bytes }, { "partial", it.partial } });
    return "EVENT plan " +
           json{ { "demander", demander }, { "need", need }, { "now", now_ns }, { "views", vs },
                 { "plan", { { "items", items }, { "stop", plan.stop }, { "need", plan.need }, { "freed", plan.freed },
                             { "shortfall", plan.shortfall } } } }.dump() + "\n";
}

}  /* namespace rad::mp */
