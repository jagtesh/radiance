/* gpu_lease.h -- cross-process GPU leases between the engines sharing one card.
 *
 * A lease is a conservative peak envelope, not allocator occupancy. One text engine may hold the
 * card with any number of image engines; each image engine reserves a fixed peak before it loads,
 * and the text engine's elastic KV cache gives that much up (Engine::memory_control). All
 * admissions serialize on one flock; the ledger is a JSON file beside it. A lease belongs to a
 * process (pid + start time) and ends when that process is gone: the text engine prunes dead
 * leases itself and grows its cache back (reconcile), so no supervisor has to outlive an engine.
 *
 *   image engine   acquire() before loading: shrink the text cache over loopback, wait for the
 *                  driver to show the memory free, then load.
 *   text engine    acquire() before sizing (headroom for images already resident), ready() once
 *                  its memory control answers, reconcile() from a timer afterwards.
 */
#pragma once
#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rad {

struct GpuLeaseOptions {
    std::string policy_path;        /* --gpu-policy */
    int64_t     peak_mib = 0;       /* --gpu-peak-mib: an image engine's envelope; 0 is a text engine */
    std::string model;              /* the served name, for messages and the ledger */
    int         port = 0;           /* this engine's loopback port (/admin/memory) */
};

class GpuLease {
public:
    using Json = nlohmann::ordered_json;
    /* A memory-control call: an empty body reads the snapshot. Returns the engine's JSON. */
    using Control = std::function<Json(const std::string& body)>;

    /* Read and validate the policy. False with *err set. */
    bool open(const GpuLeaseOptions& o, std::string* err);

    /* Take the lease. An image engine is admitted here or refused (*err). A text engine is
     * registered as starting; *initial_images_mib is what resident image engines have reserved
     * and *extra_headroom_mib the part of it their processes have not allocated yet, to be left
     * unclaimed on top of --gpu-headroom-mib. */
    bool acquire(int64_t* initial_images_mib, int64_t* extra_headroom_mib, std::string* err);

    /* Text: the engine answers memory control. Records its ceiling and applies the ledger. */
    bool ready(const Control& self, bool image_first_virtual_kv, std::string* err);

    /* Text: drop leases whose process is gone and, when the image reservations changed, resize.
     * Cheap when nothing changed. False (with *err) when a resize is still owed. */
    bool reconcile(const Control& self, std::string* err);

    /* Give the lease up early (a start that failed after admission) and let the text engine
     * regrow now rather than at its next reconcile. */
    void abandon();

    /* The ledger as last written (renamed into place, so a read without the lock sees a whole
     * file), for the memory agent's view of the other engines on the card. An empty array when
     * there is none. */
    Json ledger() const;

    bool image() const { return opt_.peak_mib > 0; }
    bool held() const { return !token_.empty(); }

    /* --shared-gpu-device / --shared-gpu-min-headroom-mib: headroom less what live clients of the
     * card already hold privately, never below the minimum. */
    static int64_t shared_headroom(const std::string& device, int64_t reserve_mib, int64_t minimum_mib,
                                   const std::string& proc_root = "/proc");
    /* Private resident VRAM of the given processes on a card (all processes when pids is null). */
    static int64_t resident_bytes(const std::string& pci_name, const std::string& proc_root,
                                  const std::vector<int64_t>* pids);
    static std::string process_identity(int64_t pid, const std::string& proc_root);

    /* Seams for tests: another engine's memory control, the process table, and the clock's step. */
    std::function<Json(int port, const std::string& body)> remote;
    std::string proc_root = "/proc";
    int64_t     self_pid = 0;          /* 0: getpid() */
    int         poll_ms = 100;
    int         free_wait_ms = 10000;

private:
    struct Locked;
    int64_t device_mib(const char* file) const;
    int64_t unspent_images_mib(const Json& state) const;
    void    wait_free(const Json& state) const;                     /* throws */
    void    apply(const Json& state, bool wait, const Control* self) const;   /* throws */
    Json    control(const Json& lease, const std::string& body, const Control* self) const;
    int64_t pid() const;

    GpuLeaseOptions opt_;
    Json        policy_;
    std::string dir_, device_;
    std::string token_;
    std::string applied_;              /* the image leases the last successful reconcile saw */
};

}  /* namespace rad */
