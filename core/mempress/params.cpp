/* params.cpp -- see params.h. */
#include "mempress/params.h"

#include "rad_core.h"

namespace rad::mp {

PolicyParams policy_params(const Config& c) {
    constexpr int64_t MiB = 1024 * 1024, GiB = 1024 * MiB;
    PolicyParams p;
    p.watermark_fraction = c.mem_watermark_fraction;
    p.vram_watermark_floor = c.mem_vram_watermark_floor_mib * MiB;
    p.host_watermark_floor = c.mem_host_watermark_floor_mib * MiB;
    p.disk_watermark_floor = c.mem_disk_watermark_floor_mib * MiB;
    p.slack_fraction = c.mem_slack_fraction;
    p.slack_cap = c.mem_slack_cap_mib * MiB;
    p.hold_min_s = (double)c.mem_hold_min_ms / 1e3;
    p.hold_multiple = c.mem_hold_restore_multiple;
    p.score_epsilon_s = (double)c.mem_score_epsilon_ms / 1e3;
    p.vram_reserve = c.mem_vram_reserve_mib * MiB;
    p.host_reserve = c.mem_host_reserve_mib * MiB;
    p.disk_reserve = c.mem_disk_reserve_gib * GiB;
    return p;
}

}  /* namespace rad::mp */
