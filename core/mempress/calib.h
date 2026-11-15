/* calib.h -- the numbers measured on this machine (docs/MEMORY_PRESSURE.md §3, §8.2, Stage 0).
 *
 * calib.json is written by scripts/mem-footprint.py calib from tools/rad_membench.cpp's results.
 * The board's mem-state-dir is /dev/shm (§5.3), which a reboot clears, so the measured file lives
 * under runtime/llama-swap/mem/ (--mem-calib). It holds facts measured on the machine, not settings:
 * thresholds, sizes and times the policy is free to choose are --mem-* options (params.h). A missing
 * or partial file falls back, key by key, to defaults(): the bandwidths §8.8 assumed before Stage 0
 * measured them, so nothing is ever sized from zero. */
#pragma once
#include "mempress/types.h"

#include <cstdint>
#include <string>

namespace rad::mp {

struct Calib {
    int64_t h2d_bps = 0;               /* pinned host -> VRAM */
    int64_t d2h_bps = 0;               /* VRAM -> pinned host */
    int64_t file_to_vram_bps = 0;      /* .rlc layout cache, O_DIRECT through pinned windows */
    int64_t container_to_vram_bps = 0; /* .rad container, same path */
    int64_t disk_write_bps = 0;        /* mem-spill-dir */
    double  commit_us_per_gib = 0;
    double  decommit_us_per_gib = 0;
    double  map_call_us = 0;           /* fixed cost of one commit call, whatever its size */
    double  free_credit_ms = 0;        /* decommit -> sysfs shows it free */
    int64_t restore_fixed_us[kSources] = {};   /* by Source */
    std::string measured_at;
};

/* §8.8's assumptions: 4.8 GiB/s file reads, 10 GiB/s across the link, and so on. */
Calib defaults();

/* Read a calib.json over defaults(). False with *err for a file that is missing or not a JSON
 * object; *out is defaults() then. Unknown keys are ignored. */
bool load(const std::string& path, Calib* out, std::string* err);
/* Write atomically (temp file, then rename). */
bool save(const std::string& path, const Calib& c, std::string* err);

/* Bytes per second for a restore from `s`; 0 for None. */
int64_t bandwidth(const Calib& c, Source s);
/* Seconds to bring `bytes` back from `s`: bytes / bandwidth + the source's fixed cost. */
double restore_s(const Calib& c, Source s, int64_t bytes);
/* Seconds to park: a clean extent is a decommit (free); a dirty one is copied D2H first. */
double park_s(const Calib& c, bool clean, int64_t bytes);
/* Seconds of commit work for `bytes` in `calls` commit calls. */
double commit_s(const Calib& c, int64_t bytes, int calls = 1);

}  /* namespace rad::mp */
