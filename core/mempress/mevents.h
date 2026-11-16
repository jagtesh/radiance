/* mevents.h -- the events a worker pushes to radiance manager on its control socket (docs/MANAGER.md
 * §12): its own extent table, so the manager has every worker's extents side by side.
 * Line: "EVENT extents <json>\n" (core/manager_protocol.h). */
#pragma once
#include "mempress/types.h"

#include <cstdint>

#include <string>
#include <vector>

namespace rad::mp {

/* This engine's view: every extent, parkable or not (the manager's policy filters). */
std::string mev_extents(const std::string& model, int in_flight, uint64_t last_active_ns, int64_t committed,
                        uint64_t engine_epoch, const std::vector<Extent>& extents);

}  /* namespace rad::mp */
