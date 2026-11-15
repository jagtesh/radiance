/* probe.cpp -- see probe.h. */
#include "mempress/probe.h"

#include <sys/statfs.h>
#include <sys/statvfs.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace rad::mp {
namespace {

namespace fs = std::filesystem;
constexpr int64_t kTmpfsMagic = 0x01021994;

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    const auto e = s.find_last_not_of(" \t\r\n");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

/* A sysfs or cgroup file holding one integer; -1 when absent or "max". */
int64_t read_int(const std::string& path) {
    const std::string s = trim(slurp(path));
    if (s.empty() || s == "max") return -1;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    return end && end != s.c_str() ? (int64_t)v : -1;
}

}  /* namespace */

int64_t parse_memory(const std::string& value) {
    std::istringstream in(value);
    int64_t amount = 0;
    std::string unit;
    if (!(in >> amount)) return 0;
    in >> unit;
    if (unit == "kB" || unit == "KiB") return amount * 1024;
    if (unit == "MiB" || unit == "mB") return amount * 1024 * 1024;
    if (unit == "GiB") return amount * 1024 * 1024 * 1024;
    return amount;
}

std::string process_identity(int64_t pid, const std::string& proc_root) {
    /* comm may contain spaces or parentheses; starttime is field 22. */
    const std::string stat = slurp(proc_root + "/" + std::to_string(pid) + "/stat");
    const auto close = stat.rfind(')');
    if (close == std::string::npos) return {};
    std::istringstream in(stat.substr(close + 1));
    std::string field;
    for (int i = 0; i < 20; ++i) if (!(in >> field)) return {};
    return field;
}

std::vector<ClientVram> resident_clients(const std::string& pci_name, const std::string& proc_root,
                                         const std::vector<int64_t>* pids) {
    std::vector<std::pair<int64_t, std::string>> dirs;
    std::error_code ec;
    if (pids) {
        for (int64_t p : *pids) dirs.push_back({p, proc_root + "/" + std::to_string(p)});
    } else {
        for (const auto& e : fs::directory_iterator(proc_root, ec)) {
            const std::string name = e.path().filename().string();
            if (!name.empty() && std::all_of(name.begin(), name.end(), ::isdigit))
                dirs.push_back({std::stoll(name), e.path().string()});
        }
        std::sort(dirs.begin(), dirs.end());
    }
    /* One DRM client can be visible through several descriptors and processes; count it once. */
    std::map<std::string, ClientVram> clients;
    for (const auto& [pid, dir] : dirs) {
        std::error_code e2;
        for (const auto& info : fs::directory_iterator(dir + "/fdinfo", e2)) {
            std::ifstream f(info.path());
            std::map<std::string, std::string> fields;
            for (std::string line; std::getline(f, line);) {
                const auto colon = line.find(':');
                if (colon != std::string::npos) fields[line.substr(0, colon)] = trim(line.substr(colon + 1));
            }
            if (fields["drm-pdev"] != pci_name || !fields.count("drm-client-id")) continue;
            const std::string id = fields["drm-client-id"];
            const int64_t resident = parse_memory(fields["drm-resident-vram"]);
            const int64_t shared = parse_memory(fields["drm-shared-vram"]);
            const ClientVram row{pid, id, std::max<int64_t>(0, resident - shared), resident, shared};
            auto it = clients.find(id);
            if (it == clients.end()) clients[id] = row;
            else { const int64_t first = it->second.pid; it->second = row; it->second.pid = first; }   /* latest reading */
        }
    }
    std::vector<ClientVram> out;
    for (auto& c : clients) out.push_back(c.second);
    return out;
}

int64_t resident_bytes(const std::string& pci_name, const std::string& proc_root, const std::vector<int64_t>* pids) {
    int64_t total = 0;
    for (const auto& c : resident_clients(pci_name, proc_root, pids)) total += c.bytes;
    return total;
}

int64_t resident_total_bytes(const std::string& pci_name, const std::string& proc_root, const std::vector<int64_t>* pids) {
    int64_t total = 0;
    for (const auto& c : resident_clients(pci_name, proc_root, pids)) total += c.resident;
    return total;
}

VramFacts probe_vram(const Roots& r) {
    VramFacts v;
    v.total = read_int(r.device + "/mem_info_vram_total");
    v.used = read_int(r.device + "/mem_info_vram_used");
    if (v.total > 0 && v.used >= 0 && v.used <= v.total) v.free = v.total - v.used;
    else v.used = v.total = -1;
    const std::string pci = fs::path(r.device).filename().string();
    if (!pci.empty()) {
        int64_t all = 0, priv = 0;
        for (const auto& c : resident_clients(pci, r.proc, nullptr)) { all += c.resident; priv += c.bytes; }
        v.resident_clients = all;
        v.private_clients = priv;
    }
    return v;
}

HostFacts probe_host(const Roots& r, int64_t pid) {
    HostFacts h;
    std::istringstream mi(slurp(r.proc + "/meminfo"));
    for (std::string line; std::getline(mi, line);) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = line.substr(0, colon);
        const int64_t v = parse_memory(trim(line.substr(colon + 1)));
        if (key == "MemTotal") h.mem_total = v;
        else if (key == "MemAvailable") h.mem_available = v;
        else if (key == "SwapTotal") h.swap_total = v;
        else if (key == "SwapFree") h.swap_free = v;
    }
    /* cgroup v2: the "0::/path" line. Walk from the leaf to the mount's root; the tightest
     * (limit - current) of any level with a limit is the room. */
    const std::string who = pid > 0 ? std::to_string(pid) : std::string("self");
    std::istringstream cg(slurp(r.proc + "/" + who + "/cgroup"));
    for (std::string line; std::getline(cg, line);) {
        if (line.rfind("0::", 0) != 0) continue;
        fs::path p = trim(line.substr(3));
        for (;;) {
            const std::string dir = r.cgroup + (p.string() == "/" ? std::string() : p.string());
            const int64_t limit = read_int(dir + "/memory.max");
            const int64_t current = read_int(dir + "/memory.current");
            if (limit >= 0 && current >= 0) {
                const int64_t room = std::max<int64_t>(0, limit - current);
                h.cgroup_room = h.cgroup_room < 0 ? room : std::min(h.cgroup_room, room);
            }
            if (p.string() == "/" || p.string().empty() || !p.has_parent_path() || p.parent_path() == p) break;
            p = p.parent_path();
        }
        break;
    }
    h.available = h.mem_available;
    if (h.cgroup_room >= 0) h.available = h.available < 0 ? h.cgroup_room : std::min(h.available, h.cgroup_room);
    return h;
}

FsFacts probe_fs(const std::string& path) {
    FsFacts f;
    struct statvfs sv{};
    if (statvfs(path.c_str(), &sv) == 0) {
        f.total = (int64_t)sv.f_blocks * (int64_t)sv.f_frsize;
        f.free = (int64_t)sv.f_bavail * (int64_t)sv.f_frsize;
    }
    struct statfs sf{};
    if (statfs(path.c_str(), &sf) == 0) f.tmpfs = (int64_t)sf.f_type == kTmpfsMagic;
    return f;
}

}  /* namespace rad::mp */
