/* probe.h -- measured supply per tier (docs/MEMORY_PRESSURE.md §3.1).
 *
 * Pure functions over file roots that tests replace with fake trees (the GpuLease::proc_root seam):
 * sysfs for the card, /proc for processes and meminfo, the cgroup v2 mount for limits, statvfs for
 * filesystems. Nothing here keeps state or reads a clock. A value that cannot be read is -1, never
 * a guess. */
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace rad::mp {

struct Roots {
    std::string device;                         /* e.g. /sys/bus/pci/devices/0000:03:00.0 */
    std::string proc = "/proc";
    std::string cgroup = "/sys/fs/cgroup";      /* the cgroup v2 mount */
};

struct VramFacts {
    int64_t total = -1, used = -1, free = -1;   /* sysfs mem_info_vram_{total,used} */
    /* Σ resident VRAM of live DRM clients (fdinfo drm-resident-vram), shared included: amdgpu
     * reports VMem-backed pools as shared, so the private figure misses them (Stage 0). */
    int64_t resident_clients = -1;
    int64_t private_clients = -1;               /* the same, less drm-shared-vram */
};

struct HostFacts {
    int64_t mem_total = -1, mem_available = -1;
    int64_t swap_total = -1, swap_free = -1;
    int64_t cgroup_room = -1;                   /* tightest limit - current over the levels; -1 none */
    int64_t available = -1;                     /* min(MemAvailable, cgroup_room) */
};

struct FsFacts {
    int64_t total = -1, free = -1;              /* statvfs, bytes available to this user */
    bool    tmpfs = false;                      /* a spill dir must not be tmpfs (§9.1) */
};

/* One DRM client's resident VRAM, by the process that showed it first. amdgpu reports VMem-backed
 * memory (hsa_amd_vmem handles: the elastic KV pool, elastic weights) under drm-shared-vram, so
 * `bytes` (private = resident - shared, GpuLease's figure) leaves it out and `resident` includes
 * it (Stage 0, docs/MEMORY_PRESSURE_STAGE0.md §8). */
struct ClientVram {
    int64_t     pid = 0;
    std::string client_id;
    int64_t     bytes = 0;      /* private: resident - shared */
    int64_t     resident = 0;   /* drm-resident-vram */
    int64_t     shared = 0;     /* drm-shared-vram */
};

/* The card. The PCI name for fdinfo is the device directory's last component. */
VramFacts probe_vram(const Roots& r);
/* meminfo plus every cgroup v2 level from the process's own up to the mount's root. `pid` 0 is
 * "self". */
HostFacts probe_host(const Roots& r, int64_t pid = 0);
FsFacts   probe_fs(const std::string& path);

/* Resident VRAM, shared included (drm-resident-vram), on PCI device `pci_name` of the given
 * processes, or of every process when pids is null; each DRM client counted once. This is the
 * attribution to use (Stage 0: VMem pools show as shared). */
int64_t resident_total_bytes(const std::string& pci_name, const std::string& proc_root, const std::vector<int64_t>* pids);
/* Private resident VRAM (drm-resident-vram - drm-shared-vram) on PCI device `pci_name` of the given
 * processes, or of every process when pids is null. A DRM client visible through several
 * descriptors and processes is counted once. Moved here from GpuLease (§6.5 row 26). */
int64_t resident_bytes(const std::string& pci_name, const std::string& proc_root, const std::vector<int64_t>* pids);
/* The same, one row per client. */
std::vector<ClientVram> resident_clients(const std::string& pci_name, const std::string& proc_root,
                                         const std::vector<int64_t>* pids);
/* A process's start time (/proc/<pid>/stat field 22), which with the pid names it uniquely; empty
 * when the process does not exist. Moved here from GpuLease. */
std::string process_identity(int64_t pid, const std::string& proc_root);

/* "123 kB" / "7 MiB" / a bare number of bytes -> bytes; 0 when unreadable. */
int64_t parse_memory(const std::string& value);

/* §3.1: what sysfs says is used beyond what the engines report. Never negative. */
inline int64_t unaccounted_vram(int64_t sysfs_used, int64_t reported) {
    return sysfs_used > reported ? sysfs_used - reported : 0;
}

}  /* namespace rad::mp */
