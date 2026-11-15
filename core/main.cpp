/* main.cpp -- the entry point: turns a command line into engine.h's startup sequence and a status
 * into an exit code.
 */
#include "engine.h"
#include "server/disabled.h"
#include "engine_hostmem.h"
#include "gen/esrgan_server.h"
#include "hf_model.h"
#include "mem/gpu_lease.h"
#include "rad_internal.h"
#include "util/stallwatch.h"
#include "diag/diag.h"
#include "manager_protocol.h"

#include <malloc.h>
#include <cstdio>
#include <cstring>

#include <string>
#include <unistd.h>

int main(int argc, char** argv) {
    /* The manager's handshake (core/manager_protocol.h): before anything else, no settings file. */
    if (argc == 2 && !std::strcmp(argv[1], RAD_MANAGER_FLAG_PROTOCOL)) {
        std::printf("%d\n", RAD_MANAGER_PROTOCOL_VERSION);
        return 0;
    }
    /* A fixed mmap threshold: blocks of 16 MiB and more are mapped and given back when freed
     * (glibc otherwise raises the threshold after the first such free, and a freed block then stays
     * in a per-thread arena for the life of the process). */
    (void)mallopt(M_MMAP_THRESHOLD, 16 << 20);
    rad::Config cfg;
    /* radiance.conf two directories above the executable: the repo root for build/bin/radiance. */
    {
        char exe[4096];
        const ssize_t n = ::readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (n > 0) {
            exe[n] = 0;
            std::string d = exe;
            for (int up = 0; up < 3 && d.find('/') != std::string::npos; ++up) d.resize(d.rfind('/'));
            rad::config_set_default_file(d + "/radiance.conf");
        }
    }
    int s = rad::config_parse(argc, argv, &cfg);
    if (s == 1) { rad::config_usage(argv[0]); return 0; }
    if (s < 0)  { rad::config_usage(argv[0]); return 2; }
    if (cfg.print_config) {
        /* Before any model resolution or device work: the options as parsed, for comparing two
         * launches or checking what a settings file supplies. */
        for (const auto& r : rad::diag::config_rows(cfg))
            if (r.flag != "--print-config")
                std::printf("%-34s %-48s [%s]\n", r.flag.c_str(), r.value.c_str(), r.source.c_str());
        return 0;
    }
    if (!cfg.disabled_model_reason.empty()) return rad::server::serve_disabled_model(cfg) < 0 ? 1 : 0;
    if (cfg.proceed_incompatible) rad::Engine::print_unsupported_banner();

    if (cfg.image_min_available_ram_mib > 0) {
        const int64_t available = rad::available_host_ram();
        if (available < 0) {
            RAD_ERR("insufficient_memory: image startup requires readable Linux MemAvailable and cgroup v2 headroom");
            return 1;
        }
        if (available < (cfg.image_min_available_ram_mib << 20)) {
            RAD_ERR("insufficient_memory: %s requires at least %lld MiB available RAM; %.2f MiB is available",
                    cfg.served_model_name.empty() ? cfg.model.c_str() : cfg.served_model_name.c_str(),
                    (long long)cfg.image_min_available_ram_mib, double(available) / (1 << 20));
            return 1;
        }
    }
    if (cfg.esrgan_host) return rad::serve_esrgan_host(cfg) < 0 ? 1 : 0;
    if (!rad::resolve_hf_model(cfg)) return 1;   /* a repo id: fetched, and --model points at it */

    /* Sharing the card (mem/gpu_lease.h). Both adjustments come before the engine sizes itself. */
    if (!cfg.shared_gpu_device.empty()) {
        try {
            cfg.gpu_headroom_mib = rad::GpuLease::shared_headroom(cfg.shared_gpu_device, cfg.gpu_headroom_mib,
                                                                  cfg.shared_gpu_min_headroom_mib);
        } catch (const std::exception& e) {
            RAD_ERR("--shared-gpu-device: %s", e.what());
            return 1;
        }
    }
    rad::GpuLease lease;
    if (!cfg.gpu_policy.empty()) {
        std::string why;
        int64_t images_mib = 0, extra_mib = 0;
        rad::GpuLeaseOptions lo;
        lo.policy_path = cfg.gpu_policy;
        lo.peak_mib = cfg.gpu_peak_mib;
        lo.model = cfg.served_model_name.empty() ? cfg.model : cfg.served_model_name;
        lo.port = cfg.port;
        if (!lease.open(lo, &why) || !lease.acquire(&images_mib, &extra_mib, &why)) {
            RAD_ERR("%s", why.c_str());
            return 1;
        }
        if (!lease.image()) {
            cfg.gpu_headroom_mib += extra_mib;
            if (cfg.image_first_virtual_kv) cfg.initial_image_reservation_mib = images_mib;
        }
    } else if (cfg.gpu_peak_mib > 0 || cfg.image_first_virtual_kv) {
        RAD_ERR("--gpu-peak-mib and --image-first-virtual-kv need --gpu-policy");
        return 2;
    }

    rad::Engine engine(std::move(cfg));
    engine.set_gpu_lease(&lease);

    /* A startup that stops logging reports where it waits (util/stallwatch.h). Two minutes
     * comfortably covers the slowest normal step, such as a container read from a slow disk. The
     * watch goes on into serve() and ends when the server listens. */
    auto watch = std::make_unique<rad::StallWatch>("startup", 120000);
    s = engine.start();
    if (s < 0 || engine.config().debug_graph) watch.reset();
    if (s < 0) {
        /* start() logged the error; the report adds the machine and the decisions made so far. */
        engine.print_startup_report(s);
        lease.abandon();
        return 1;
    }

    if (engine.config().debug_graph) return engine.dump();
    s = engine.serve(std::move(watch));
    if (s < 0) {
        /* serve() can also refuse before listening (e.g. a template default the template
         * rejects, an unholdable thinking budget). */
        if (!engine.startup_report_printed()) engine.print_startup_report(s);
        return 1;
    }
    return 0;
}
