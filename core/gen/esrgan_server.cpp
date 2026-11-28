#include "gen/esrgan_server.h"
#include "gen/esrgan_adapter.h"
#include "../../arch/esrgan/esrgan.h"
#include "build/startup.h"
#include "plugin/registry.h"
#include "server/server.h"
#include "rad_internal.h"

namespace rad {
int serve_esrgan_host(const Config& cfg) {
    Registry registry;
    registry.set_no_device_code(true);
    std::vector<std::string> dirs;
    for (const auto& home : rad_home_dirs(cfg.radiance_home)) dirs.push_back(home + "/kernels");
    // Only host kernels are selected. No GPU plugin or GPU device is initialized.
    if (registry.load_dirs(dirs, {"libavx", "libref"}) < 0) {
        RAD_ERR("ESRGAN host kernel loading failed");
        return RAD_E_STATE;
    }
    gen::esrgan::Model model;
    std::string why;
    int status = model.load(cfg.model, registry, &why);
    if (status < 0) { RAD_ERR("ESRGAN host checkpoint: %s", why.c_str()); return status; }
    gen::esrgan::Adapter adapter([&](const mm::FrameRGBA& input, const std::atomic<bool>& cancel,
                                     mm::FrameRGBA* output, std::string* message) {
        return model.upscale(input, cancel, output, message);
    }, 1);
    server::Deps deps;
    deps.upscale = &adapter;
    server::ServerOptions options;
    options.image_model = true;
    options.model_id = cfg.served_model_name.empty() ? "4x-ESRGAN" : cfg.served_model_name;
    options.model_path = cfg.model;
    options.host = cfg.host; options.port = cfg.port; options.api_key = cfg.api_key;
    options.local_hosts = cfg.allow_hosts; options.trusted_proxies = cfg.trusted_proxies;
    // The host evaluator is deliberately single-flight: each admitted image can allocate a
    // large tiled output and workspace. The hold survives HTTP disconnect until work retires.
    options.queue_depth = 1;
    options.max_seqs = 1;
    options.admission_policy = cfg.admission_policy;
    options.retry_after_s = cfg.retry_after_s;
    options.n_threads = server::idle_workers(cfg.http_threads);
    options.read_timeout_s = cfg.http_read_timeout_s;
    options.write_timeout_s = cfg.http_write_timeout_s;
    options.keep_alive_timeout_s = cfg.http_keep_alive_timeout_s;
    options.max_body_bytes = size_t(cfg.http_max_body_mib) << 20;
    options.cors = cfg.cors;
    options.engine_info = R"({"backend":"host","model":"4x-ESRGAN","experimental":true})";
    server::Server server(deps, options);
    RAD_INFO("ESRGAN experimental host runtime listening on %s:%d", cfg.host.c_str(), cfg.port);
    return server.run();
}
}
