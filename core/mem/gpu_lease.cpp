/* gpu_lease.cpp -- see gpu_lease.h. */
#include "mem/gpu_lease.h"

#include "cpp-httplib/httplib.h"

#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace rad {
namespace {

constexpr int64_t kMiB = 1024 * 1024;
namespace fs = std::filesystem;
using Json = GpuLease::Json;
using Clock = std::chrono::steady_clock;

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return f ? s.str() : std::string();
}

int64_t memory_bytes(const std::string& value) {
    std::istringstream in(value);
    int64_t amount = 0;
    std::string unit;
    if (!(in >> amount)) return 0;
    in >> unit;
    if (unit == "KiB") return amount * 1024;
    if (unit == "MiB") return amount * kMiB;
    if (unit == "GiB") return amount * kMiB * 1024;
    return amount;
}

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

/* A competing control operation has not submitted this request; retrying the explicit busy
 * answer cannot duplicate a resize or an eviction. */
Json retry_busy(const std::function<Json()>& call, int poll_ms) {
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    for (;;) {
        Json r = call();
        if (r.value("error", std::string()) != "memory control already pending") return r;
        if (Clock::now() >= deadline) throw std::runtime_error("memory control remained busy for 30 seconds");
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(poll_ms, 20)));
    }
}

Json http_control(int port, const std::string& body) {
    httplib::Client c("127.0.0.1", port);
    c.set_connection_timeout(30);
    c.set_read_timeout(30);
    c.set_write_timeout(30);
    const auto r = body.empty() ? c.Get("/admin/memory") : c.Post("/admin/memory", body, "application/json");
    if (!r) throw std::runtime_error("text engine on port " + std::to_string(port) + " did not answer memory control");
    Json j = Json::parse(r->body, nullptr, false);
    if (j.is_discarded() || !j.is_object())
        throw std::runtime_error("text engine on port " + std::to_string(port) + " answered memory control with HTTP " +
                                 std::to_string(r->status) + " and no JSON object");
    return j;
}

int64_t sum_images(const Json& state) {
    int64_t n = 0;
    for (const auto& l : state) if (l.value("kind", "") == "image") n += l.value("peak_mib", (int64_t)0);
    return n;
}

}  /* namespace */

/* ------------------------------------------------------------------ process and device facts */

std::string GpuLease::process_identity(int64_t pid, const std::string& proc_root) {
    /* comm may contain spaces or parentheses; starttime is field 22. */
    const std::string stat = slurp(proc_root + "/" + std::to_string(pid) + "/stat");
    const auto close = stat.rfind(')');
    if (close == std::string::npos) return {};
    std::istringstream in(stat.substr(close + 1));
    std::string field;
    for (int i = 0; i < 20; ++i) if (!(in >> field)) return {};
    return field;
}

int64_t GpuLease::resident_bytes(const std::string& pci_name, const std::string& proc_root,
                                 const std::vector<int64_t>* pids) {
    std::vector<std::string> dirs;
    std::error_code ec;
    if (pids) {
        for (int64_t p : *pids) dirs.push_back(proc_root + "/" + std::to_string(p));
    } else {
        for (const auto& e : fs::directory_iterator(proc_root, ec)) {
            const std::string name = e.path().filename().string();
            if (!name.empty() && std::all_of(name.begin(), name.end(), ::isdigit)) dirs.push_back(e.path().string());
        }
    }
    /* One DRM client can be visible through several descriptors and processes; count it once. */
    std::map<std::string, int64_t> clients;
    for (const std::string& dir : dirs) {
        std::error_code e2;
        for (const auto& info : fs::directory_iterator(dir + "/fdinfo", e2)) {
            std::ifstream f(info.path());
            std::map<std::string, std::string> fields;
            for (std::string line; std::getline(f, line);) {
                const auto colon = line.find(':');
                if (colon != std::string::npos) fields[line.substr(0, colon)] = trim(line.substr(colon + 1));
            }
            if (fields["drm-pdev"] != pci_name || !fields.count("drm-client-id")) continue;
            clients[fields["drm-client-id"]] = std::max<int64_t>(
                0, memory_bytes(fields["drm-resident-vram"]) - memory_bytes(fields["drm-shared-vram"]));
        }
    }
    int64_t total = 0;
    for (const auto& c : clients) total += c.second;
    return total;
}

int64_t GpuLease::shared_headroom(const std::string& device, int64_t reserve_mib, int64_t minimum_mib,
                                  const std::string& proc_root) {
    const int64_t used = std::strtoll(slurp(device + "/mem_info_vram_used").c_str(), nullptr, 10);
    const int64_t capacity = std::strtoll(slurp(device + "/mem_info_vram_total").c_str(), nullptr, 10);
    if (capacity <= 0 || used < 0 || used > capacity) throw std::runtime_error("invalid shared GPU memory accounting");
    /* Device-wide usage can include retired allocations awaiting driver cleanup. Credit only
     * private resident allocations belonging to live DRM clients. */
    const int64_t resident = std::min(used, resident_bytes(fs::path(device).filename().string(), proc_root, nullptr));
    return std::max(minimum_mib, reserve_mib - resident / kMiB);
}

int64_t GpuLease::pid() const { return self_pid > 0 ? self_pid : (int64_t)::getpid(); }

int64_t GpuLease::device_mib(const char* file) const {
    return std::strtoll(slurp(device_ + "/" + file).c_str(), nullptr, 10) / kMiB;
}

/* ------------------------------------------------------------------ the ledger */

/* The flock, with the ledger read under it and written back when the scope ends. Leases whose
 * process is gone (or whose pid now names another process) are dropped on every read. */
struct GpuLease::Locked {
    int fd = -1;
    std::string path;
    Json state = Json::array();
    bool pruned = false;

    Locked(const GpuLease& g) : path(g.dir_ + "/leases.json") {
        fd = ::open((g.dir_ + "/leases.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        if (fd < 0 || ::flock(fd, LOCK_EX) != 0) {
            if (fd >= 0) ::close(fd);
            fd = -1;
            throw std::runtime_error("cannot lock the GPU lease ledger in " + g.dir_);
        }
        const Json read = Json::parse(slurp(path), nullptr, false);
        if (read.is_array())
            for (const auto& l : read) {
                const std::string identity = l.is_object() ? l.value("identity", std::string()) : std::string();
                if (!identity.empty() && l.contains("pid") && l["pid"].is_number_integer() &&
                    process_identity(l["pid"].get<int64_t>(), g.proc_root) == identity)
                    state.push_back(l);
                else
                    pruned = true;
            }
    }
    ~Locked() {
        if (fd < 0) return;
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::trunc);
            f << state.dump(2) << "\n";
        }
        std::error_code ec;
        fs::rename(tmp, path, ec);
        ::close(fd);    /* releases the flock */
    }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;
};

bool GpuLease::open(const GpuLeaseOptions& o, std::string* err) {
    opt_ = o;
    policy_ = Json::parse(slurp(o.policy_path), nullptr, false);
    if (!policy_.is_object()) { *err = "--gpu-policy: " + o.policy_path + " is not a readable JSON object"; return false; }
    for (const char* key : {"safety_mib", "minimum_kv_mib", "admission_timeout_seconds"})
        if (!policy_.contains(key) || !policy_[key].is_number_integer() || policy_[key].get<int64_t>() <= 0) {
            *err = std::string("--gpu-policy: ") + key + " must be a positive integer";
            return false;
        }
    if (policy_.contains("minimum_context_tokens") &&
        (!policy_["minimum_context_tokens"].is_number_integer() || policy_["minimum_context_tokens"].get<int64_t>() <= 0)) {
        *err = "--gpu-policy: minimum_context_tokens must be a positive integer";
        return false;
    }
    device_ = policy_.value("device", std::string());
    dir_ = policy_.value("state_directory", std::string());
    if (device_.empty() || dir_.empty()) { *err = "--gpu-policy: device and state_directory are required"; return false; }
    if (image() && o.peak_mib <= policy_["safety_mib"].get<int64_t>()) {
        *err = "--gpu-peak-mib must exceed the policy's safety_mib";
        return false;
    }
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) { *err = "--gpu-policy: cannot create " + dir_ + ": " + ec.message(); return false; }
    if (!remote) remote = http_control;
    return true;
}

GpuLease::Json GpuLease::control(const Json& lease, const std::string& body, const Control* self) const {
    if (self && lease.value("pid", (int64_t)0) == pid()) return retry_busy([&] { return (*self)(body); }, poll_ms);
    const int port = lease.value("port", 0);
    return retry_busy([&] { return remote(port, body); }, poll_ms);
}

int64_t GpuLease::unspent_images_mib(const Json& state) const {
    const std::string pci = fs::path(device_).filename().string();
    int64_t unspent = 0;
    for (const auto& l : state) {
        if (l.value("kind", "") != "image") continue;
        const std::vector<int64_t> owner{l.value("pid", (int64_t)0)};
        unspent += std::max<int64_t>(0, l.value("peak_mib", (int64_t)0) - resident_bytes(pci, proc_root, &owner) / kMiB);
    }
    return unspent;
}

void GpuLease::wait_free(const Json& state) const {
    const auto deadline = Clock::now() + std::chrono::milliseconds(free_wait_ms);
    for (;;) {
        const int64_t free = device_mib("mem_info_vram_total") - device_mib("mem_info_vram_used");
        if (free >= unspent_images_mib(state) + policy_["safety_mib"].get<int64_t>()) return;
        if (Clock::now() >= deadline) throw std::runtime_error("device has insufficient free memory after confirmed KV shrink");
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min(poll_ms, 50)));
    }
}

/* Bring every ready text engine's KV budget to what the image leases in `state` leave it. */
void GpuLease::apply(const Json& state, bool wait, const Control* self) const {
    const int64_t images = sum_images(state);
    for (const auto& text : state) {
        if (text.value("kind", "") != "text" || !text.value("ready", false)) continue;
        /* A text engine resizes itself from reconcile(); another text engine is reached over HTTP. */
        const Json status = control(text, "", self);
        if (!status.value("supported", false)) throw std::runtime_error("running text engine does not support dynamic KV budgeting");
        const int64_t max_kv = text.value("max_kv_mib", (int64_t)0);
        const int64_t baseline = text.value("image_first_virtual_kv", false) ? text.value("initial_kv_mib", (int64_t)0) : max_kv;
        const int64_t target = std::min(max_kv, baseline + text.value("initial_images_mib", (int64_t)0) - images);
        /* The engine reports its own physical floor (one sequence and its first cache blocks);
         * the policy minimum still applies. */
        const int64_t floor = std::max(policy_["minimum_kv_mib"].get<int64_t>(),
                                       (status.value("kv_min_bytes", (int64_t)0) + kMiB - 1) / kMiB);
        if (target < floor)
            throw std::runtime_error("image reservations would leave insufficient LLM cache: " + std::to_string(target) +
                                     " MiB would remain and " + text.value("model", std::string("the text model")) +
                                     " needs at least " + std::to_string(floor) + " MiB");
        Json request = {{"kv_budget_mib", target},
                        {"evict_idle", target * kMiB < status.value("kv_committed_bytes", (int64_t)0)},
                        {"drain", wait}};
        /* The engine gives up sequence slots to fit, keeping the most that leave this context. */
        if (policy_.contains("minimum_context_tokens")) request["min_context_tokens"] = policy_["minimum_context_tokens"];
        const auto deadline = Clock::now() + std::chrono::seconds(wait ? policy_["admission_timeout_seconds"].get<int64_t>() : 0);
        for (;;) {
            const Json result = control(text, request.dump(), self);
            const int http = result.value("http_status", 200);
            if (http == 200) {
                /* Physical backing, including retained partial mapping granules, must fit. */
                if (result.value("kv_committed_bytes", (int64_t)0) > target * kMiB)
                    throw std::runtime_error("engine did not confirm the requested physical KV budget");
                break;
            }
            if (http != 409 || Clock::now() >= deadline) {
                /* Undo a temporary drain. Preserve the current capacity on failure. */
                try {
                    const Json current = control(text, "", self);
                    control(text, Json{{"max_context_tokens", current.value("context_limit", (int64_t)0)}, {"drain", false}}.dump(), self);
                } catch (const std::exception&) {}
                throw std::runtime_error("GPU budget admission refused: " + result.value("error", std::string("unknown engine response")));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        }
    }
}

/* ------------------------------------------------------------------ lifecycle */

bool GpuLease::acquire(int64_t* initial_images_mib, int64_t* extra_headroom_mib, std::string* err) try {
    *initial_images_mib = 0;
    *extra_headroom_mib = 0;
    std::random_device rd;
    char token[33];
    std::snprintf(token, sizeof token, "%08x%08x%08x%08x", rd(), rd(), rd(), rd());
    Json lease = {{"token", token}, {"pid", pid()}, {"identity", process_identity(pid(), proc_root)},
                  {"model", opt_.model}, {"kind", image() ? "image" : "text"}, {"port", opt_.port}, {"device", device_}};
    Locked lock(*this);
    Json& state = lock.state;
    auto any = [&](const std::function<bool(const Json&)>& f) { return std::any_of(state.begin(), state.end(), f); };
    if (!image()) {
        if (any([](const Json& l) { return l.value("kind", "") == "text"; }))
            throw std::runtime_error("only one text model may own the GPU");
        const int64_t images = sum_images(state);
        lease["initial_images_mib"] = images;
        lease["ready"] = false;
        /* Leave unclaimed what resident image engines have reserved and not yet allocated. */
        std::vector<int64_t> owners;
        for (const auto& l : state) if (l.value("kind", "") == "image") owners.push_back(l.value("pid", (int64_t)0));
        const int64_t resident = resident_bytes(fs::path(device_).filename().string(), proc_root, &owners) / kMiB;
        *initial_images_mib = images;
        *extra_headroom_mib = std::max<int64_t>(0, images - resident);
        state.push_back(lease);
        token_ = token;
        return true;
    }
    if (any([](const Json& l) { return l.value("kind", "") == "text" && !l.value("ready", false); }))
        throw std::runtime_error("text engine is starting; retry image admission after readiness");
    lease["peak_mib"] = opt_.peak_mib;
    lease["budget"] = {{"reservation_mib", opt_.peak_mib}, {"method", "native-fixed-envelope"}};
    if (!any([](const Json& l) { return l.value("kind", "") == "text"; })) {
        /* Reserve all idle image envelopes too; current free memory alone can include capacity
         * those loaded models will use in their next inference. */
        if (sum_images(state) + opt_.peak_mib + policy_["safety_mib"].get<int64_t>() > device_mib("mem_info_vram_total"))
            throw std::runtime_error("image peak reservations exceed GPU capacity");
    }
    state.push_back(lease);
    try {
        apply(state, true, nullptr);
        wait_free(state);
    } catch (...) {
        state.erase(state.end() - 1);
        try { apply(state, false, nullptr); } catch (const std::exception&) {}
        throw;
    }
    token_ = token;
    return true;
} catch (const std::exception& e) {
    *err = e.what();
    return false;
}

bool GpuLease::ready(const Control& self, bool image_first_virtual_kv, std::string* err) try {
    const Json status = retry_busy([&] { return self(""); }, poll_ms);
    if (!status.value("supported", false)) throw std::runtime_error("text backend lacks runtime KV control");
    Locked lock(*this);
    for (auto& l : lock.state) {
        if (l.value("token", std::string()) != token_) continue;
        l["ready"] = true;
        l["max_kv_mib"] = (status.value("kv_max_bytes", (int64_t)0) + kMiB - 1) / kMiB;
        l["initial_kv_mib"] = status.value("kv_committed_bytes", (int64_t)0) / kMiB;
        l["image_first_virtual_kv"] = image_first_virtual_kv && status.value("image_first_virtual_kv", false);
        apply(lock.state, true, &self);
        applied_.clear();
        for (const auto& i : lock.state)
            if (i.value("kind", "") == "image") applied_ += i.value("token", std::string()) + ":" + std::to_string(i.value("peak_mib", (int64_t)0)) + ",";
        return true;
    }
    throw std::runtime_error("this engine's GPU lease is no longer in the ledger");
} catch (const std::exception& e) {
    *err = e.what();
    return false;
}

bool GpuLease::reconcile(const Control& self, std::string* err) try {
    if (token_.empty() || image()) return true;
    Locked lock(*this);
    std::string seen;
    for (const auto& l : lock.state)
        if (l.value("kind", "") == "image") seen += l.value("token", std::string()) + ":" + std::to_string(l.value("peak_mib", (int64_t)0)) + ",";
    if (seen == applied_) return true;
    /* Growth after an image engine left. Its VRAM can still be draining from the driver, in
     * which case the engine refuses the larger budget and the next tick tries again. */
    apply(lock.state, false, &self);
    applied_ = seen;
    return true;
} catch (const std::exception& e) {
    *err = e.what();
    return false;
}

void GpuLease::abandon() {
    if (token_.empty()) return;
    try {
        Locked lock(*this);
        Json kept = Json::array();
        for (const auto& l : lock.state) if (l.value("token", std::string()) != token_) kept.push_back(l);
        lock.state = kept;
        /* Retaining a smaller cache is safe; the text engine's reconcile grows it otherwise. */
        if (image()) try { apply(lock.state, false, nullptr); } catch (const std::exception&) {}
    } catch (const std::exception&) {}
    token_.clear();
}

}  /* namespace rad */
