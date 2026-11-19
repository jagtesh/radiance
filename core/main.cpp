/* main.cpp -- the entry point: turns a command line into engine.h's startup sequence and a status
 * into an exit code.
 */
#include "manager_protocol.h"
#include "engine.h"
#include "server/disabled.h"
#include "engine_hostmem.h"
#include "gen/esrgan_server.h"
#include "hf_model.h"
#include "rad_internal.h"
#include "util/stallwatch.h"
#include "util/simd.h"
#include "diag/diag.h"
#include "manager_protocol.h"

#include <malloc.h>
#include <cstdio>
#include <cstring>

#include <string>
#include <unistd.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* The build targets the CPU it was built on (CMakeLists.txt, RAD_HOST_ARCH): on another CPU any
 * function may already hold an instruction it lacks. This one is compiled for the baseline and runs
 * before every other constructor, so the refusal is a message, not SIGILL. */
__attribute__((constructor(101), target("arch=x86-64"))) static void rad_require_build_cpu() {
    __builtin_cpu_init();
    const char* missing = nullptr;
#ifdef __AVX2__
    if (!__builtin_cpu_supports("avx2")) missing = "AVX2";
#endif
#ifdef __FMA__
    if (!__builtin_cpu_supports("fma")) missing = "FMA";
#endif
#ifdef __F16C__
    if (!__builtin_cpu_supports("f16c")) missing = "F16C";
#endif
#ifdef __BMI2__
    if (!__builtin_cpu_supports("bmi2")) missing = "BMI2";
#endif
#ifdef __AVXVNNI__
    if (!__builtin_cpu_supports("avxvnni")) missing = "AVX-VNNI";
#endif
#ifdef __AVX512F__
    if (!__builtin_cpu_supports("avx512f")) missing = "AVX-512F";
#endif
    if (missing) {
        static const char a[] = "radiance: this build targets the CPU it was built on, and this CPU lacks ";
        static const char b[] = "; rebuild here (or configure with -DRAD_HOST_ARCH=x86-64-v3 or empty)\n";
        (void)!write(2, a, sizeof a - 1);
        (void)!write(2, missing, std::strlen(missing));
        (void)!write(2, b, sizeof b - 1);
        _exit(1);
    }
}
#endif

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
    rad::simd::set_resize_fma(cfg.resize_fma);
    if (!cfg.disabled_model_reason.empty()) return rad::server::serve_disabled_model(cfg) < 0 ? 1 : 0;
    if (cfg.proceed_incompatible) rad::Engine::print_unsupported_banner();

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
        return engine.bind_failed() ? RAD_MANAGER_EXIT_CANNOT_BIND : 1;
    }
    return 0;
}
