/* engine_hostmem.cpp -- see engine_hostmem.h. */
#include "engine_hostmem.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace rad {

static bool cgroup_room(const std::string& dir, bool v2, int64_t* room, bool credit_file_cache) {
    auto read_ll = [](const std::string& f, long long* v) {
        std::ifstream in(f);
        std::string t;
        if (!(in >> t)) return false;
        char* e = nullptr;
        errno = 0;
        *v = std::strtoll(t.c_str(), &e, 10);
        return e && *e == '\0' && errno != ERANGE && *v >= 0;
    };
    auto stat_ll = [](const std::string& f, const char* key, long long* v) {
        std::ifstream in(f);
        std::string k;
        long long x = 0;
        while (in >> k >> x) if (k == key) { *v = x; return true; }
        return false;
    };
    long long lim = 0, used = 0, file = 0;
    if (v2) {
        if (!read_ll(dir + "/memory.max", &lim)) return false;           /* "max" fails to parse */
        if (!read_ll(dir + "/memory.current", &used)) return false;
        if (credit_file_cache) (void)stat_ll(dir + "/memory.stat", "file", &file);
    } else {
        if (!read_ll(dir + "/memory.limit_in_bytes", &lim) || lim >= ((long long)1 << 62))
            return false;
        if (!read_ll(dir + "/memory.usage_in_bytes", &used)) return false;
        if (credit_file_cache && !stat_ll(dir + "/memory.stat", "total_cache", &file))
            (void)stat_ll(dir + "/memory.stat", "cache", &file);
    }
    const long long hard = used > file ? used - file : 0;
    *room = lim > hard ? (int64_t)(lim - hard) : 0;
    return true;
}

bool cgroup_room(const std::string& dir, bool v2, int64_t* room) {
    return cgroup_room(dir, v2, room, true);
}

void cgroup_levels(const std::string& root, std::string path, bool v2,
                   const std::function<bool(const std::string& dir, int64_t room)>& visit,
                   bool credit_file_cache) {
    for (;;) {
        const std::string dir = root + (path == "/" ? std::string() : path);
        int64_t room = 0;
        if (cgroup_room(dir, v2, &room, credit_file_cache) && !visit(dir, room)) return;
        if (path.empty() || path == "/") break;
        const size_t up = path.find_last_of('/');
        path = up == 0 || up == std::string::npos ? "/" : path.substr(0, up);
    }
}

/* mountinfo describes paths with octal escapes for whitespace and backslashes. */
static std::string mount_path(const std::string& field) {
    std::string path;
    for (size_t i = 0; i < field.size(); ++i) {
        if (field[i] == '\\' && i + 3 < field.size() &&
            field[i + 1] >= '0' && field[i + 1] <= '7' &&
            field[i + 2] >= '0' && field[i + 2] <= '7' &&
            field[i + 3] >= '0' && field[i + 3] <= '7') {
            path += char((field[i + 1] - '0') * 64 + (field[i + 2] - '0') * 8 + field[i + 3] - '0');
            i += 3;
        } else {
            path += field[i];
        }
    }
    return path;
}

static std::string cgroup_mount_root(const std::string& proc, const std::string& mount) {
    std::ifstream mounts(proc + "/self/mountinfo");
    std::string line;
    while (std::getline(mounts, line)) {
        const size_t separator = line.find(" - cgroup2 ");
        if (separator == std::string::npos) continue;
        std::istringstream fields(line.substr(0, separator));
        std::string id, parent, device, root, at;
        if ((fields >> id >> parent >> device >> root >> at) && mount_path(at) == mount)
            return mount_path(root);
    }
    return {};
}

int64_t available_host_ram(const std::string& proc, const std::string& cgroup) {
    int64_t available = -1;
    std::ifstream meminfo(proc + "/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        if (!line.starts_with("MemAvailable:")) continue;
        std::istringstream field(line.substr(sizeof("MemAvailable:") - 1));
        int64_t kib = 0;
        std::string unit;
        if ((field >> kib >> unit) && unit == "kB" && kib >= 0 && kib <= INT64_MAX / 1024)
            available = kib * 1024;
        break;
    }
    if (available < 0) return -1;

    std::ifstream membership(proc + "/self/cgroup");
    while (std::getline(membership, line)) {
        if (!line.starts_with("0::/")) continue;
        std::string path = line.substr(3);
        const std::string root = cgroup_mount_root(proc, cgroup);
        if (root.empty()) return -1;
        /* A subtree mount can expose a host-relative path. A cgroup namespace can
         * already report the membership relative to that root. */
        if (root != "/" && (path == root || path.starts_with(root + "/")))
            path.erase(0, root.size());
        for (const auto& part : std::filesystem::path(path)) if (part == "..") return -1;
        std::error_code ec;
        if (!std::filesystem::is_directory(cgroup + path, ec)) return -1;
        cgroup_levels(cgroup, path.empty() ? "/" : path, true, [&](const std::string&, int64_t room) {
            available = std::min(available, room);
            return available > 0;
        }, false);
        return available;
    }
    return -1;
}

}  /* namespace rad */
