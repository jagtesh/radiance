/* mevents.h -- the events a worker pushes to radiance manager on its control socket (docs/MANAGER.md
 * §12, phase 3b shadow mode): its own extent table as the board's arbiters see it, and the plans
 * its arbiter makes, so the manager can plan from its own table and log where it disagrees.
 * Lines: "EVENT extents <json>\n" and "EVENT plan <json>\n" (core/manager_protocol.h). */
#pragma once
#include "mempress/policy.h"

#include <string>
#include <vector>

namespace rad::mp {

/* This engine's view: what an arbiter's EngineView holds for it (every extent, parkable or not;
 * the manager's policy filters as the board's does). */
std::string mev_extents(const std::string& model, int in_flight, uint64_t last_active_ns, int64_t committed,
                        uint64_t engine_epoch, const std::vector<Extent>& extents);

/* A plan an arbiter chose: the views' ids and models (and how many extents each had, after the
 * arbiter's own filtering), what it asked for, its clock, and the plan. */
std::string mev_plan(const std::string& demander, int64_t need, uint64_t now_ns, const std::vector<EngineView>& views,
                     const Plan& plan);

}  /* namespace rad::mp */
