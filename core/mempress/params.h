/* params.h -- the policy's tunables, taken from the engine's options (docs/MEMORY_PRESSURE.md §9).
 *
 * Nothing in core/mempress hard-codes a threshold, size, ratio, time or count: each is a --mem-*
 * option in core/config.cpp with its built-in default in Config (core/rad_core.h), listed in
 * radiance.defaults.conf. The pure policy functions take them as a PolicyParams, so a test can
 * vary any of them; policy_params(Config{}) is the built-in defaults. Measured facts about the
 * machine are not here: they are calib.json (calib.h), whose path is --mem-calib. */
#pragma once
#include <cstdint>

namespace rad {
struct Config;
}

namespace rad::mp {

struct PolicyParams {
    double  watermark_fraction;     /* W = max(floor, fraction x capacity)          --mem-watermark-fraction */
    int64_t vram_watermark_floor;   /* bytes                                        --mem-vram-watermark-floor-mib */
    int64_t host_watermark_floor;   /*                                              --mem-host-watermark-floor-mib */
    int64_t disk_watermark_floor;   /*                                              --mem-disk-watermark-floor-mib */
    double  slack_fraction;         /* claim slack = min(fraction x W, cap)         --mem-slack-fraction */
    int64_t slack_cap;              /* bytes                                        --mem-slack-cap-mib */
    double  hold_min_s;             /* T_hold = max(min, multiple x restore_s)      --mem-hold-min-ms */
    double  hold_multiple;          /*                                              --mem-hold-restore-multiple */
    double  score_epsilon_s;        /* V = idle / (restore + park + epsilon)        --mem-score-epsilon-ms */
    int64_t vram_reserve;           /* R_vram                                       --mem-vram-reserve-mib */
    int64_t host_reserve;           /* R_host                                       --mem-host-reserve-mib */
    int64_t disk_reserve;           /* R_disk                                       --mem-disk-reserve-gib */
};

PolicyParams policy_params(const Config& c);

}  /* namespace rad::mp */
