/* main.cpp -- the entry point: turns a command line into engine.h's startup sequence and a status
 * into an exit code.
 */
#include "engine.h"
#include "server/disabled.h"
#include "engine_hostmem.h"
#include "gen/esrgan_server.h"
#include "hf_model.h"
#include "rad_internal.h"
#include "util/stallwatch.h"

int main(int argc, char** argv) {
    rad::Config cfg;
    int s = rad::config_parse(argc, argv, &cfg);
    if (s == 1) { rad::config_usage(argv[0]); return 0; }
    if (s < 0)  { rad::config_usage(argv[0]); return 2; }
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

    rad::Engine engine(std::move(cfg));

    /* A startup that stops logging reports where it waits (util/stallwatch.h). Two minutes
     * comfortably covers the slowest normal step, such as a container read from a slow disk. The
     * watch goes on into serve() and ends when the server listens. */
    auto watch = std::make_unique<rad::StallWatch>("startup", 120000);
    s = engine.start();
    if (s < 0 || engine.config().debug_graph) watch.reset();
    if (s < 0) {
        /* start() logged the error; the report adds the machine and the decisions made so far. */
        engine.print_startup_report(s);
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
