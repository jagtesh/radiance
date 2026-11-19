/* gen/lora_conf.cpp -- see lora_conf.h. */
#include "lora_conf.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace rad::gen {
namespace {

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

bool plain_name(const std::string& n) {
    if (n.empty() || n.size() > 200) return false;
    for (char c : n)
        if (!(std::isalnum((unsigned char)c) || c == '_' || c == '-' || c == '.')) return false;
    return true;
}

struct Line { std::string key, value; int n; };
struct Section { std::string model, profile; int n; std::vector<Line> lines; };

}  /* namespace */

LoraSet load_lora_conf(const std::string& path, const std::string& model, const std::string& lora_dir) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(path + ": cannot read the file");
    auto bad = [&](int n, const std::string& why) {
        throw std::runtime_error(path + ":" + std::to_string(n) + ": " + why);
    };
    std::vector<Section> secs;
    std::set<std::string> seen;
    std::string raw;
    for (int n = 1; std::getline(in, raw); ++n) {
        std::string s = raw;
        for (size_t k = 0; k < s.size(); ++k)
            if ((s[k] == '#' || s[k] == ';') && (k == 0 || s[k - 1] == ' ' || s[k - 1] == '\t')) {
                s.resize(k);
                break;
            }
        s = trim(s);
        if (s.empty()) continue;
        if (s.front() == '[') {
            if (s.back() != ']') bad(n, "a section header ends with ']'");
            const std::string name = trim(s.substr(1, s.size() - 2));
            const size_t colon = name.find(':');
            Section sec{ trim(name.substr(0, colon)), colon == std::string::npos ? "" : trim(name.substr(colon + 1)), n, {} };
            if (!plain_name(sec.model) || (colon != std::string::npos && !plain_name(sec.profile)))
                bad(n, "[" + name + "]: a section is [MODEL] or [MODEL:PROFILE], names of letters, digits, '_', '-', '.'");
            if (!seen.insert(name).second) bad(n, "[" + name + "] twice");
            secs.push_back(std::move(sec));
            continue;
        }
        const size_t eq = s.find('=');
        if (eq == std::string::npos || secs.empty()) bad(n, "expected 'name = value' inside a [section]");
        Line l{ trim(s.substr(0, eq)), trim(s.substr(eq + 1)), n };
        for (const Line& o : secs.back().lines)
            if (o.key == l.key) bad(n, l.key + " twice in its section");
        secs.back().lines.push_back(std::move(l));
    }
    const std::string base = path.find('/') == std::string::npos ? "." : path.substr(0, path.rfind('/'));
    /* Every model's LoRA names first, so a profile can be checked against its model's. */
    std::map<std::string, std::map<std::string, std::string>> loras;   /* model -> name -> file */
    for (const Section& sec : secs) {
        if (!sec.profile.empty()) continue;
        auto& files = loras[sec.model];
        for (const Line& l : sec.lines) {
            if (!plain_name(l.key)) bad(l.n, "'" + l.key + "' is not a LoRA name (letters, digits, '_', '-', '.')");
            const std::string sfx = ".safetensors";
            const std::string& v = l.value;
            if (v.size() <= sfx.size() || v.compare(v.size() - sfx.size(), sfx.size(), sfx))
                bad(l.n, l.key + ": the file must be a .safetensors");
            if (v.find("..") != std::string::npos) bad(l.n, l.key + ": the file cannot contain '..'");
            files[l.key] = v;
        }
    }
    LoraSet out;
    std::map<std::string, size_t> profiles;
    for (const Section& sec : secs) {
        if (sec.profile.empty()) continue;
        if (++profiles[sec.model] > 32) bad(sec.n, sec.model + " has more than 32 profiles");
        const auto have = loras.find(sec.model);
        std::vector<std::pair<std::string, double>> stack;
        for (const Line& l : sec.lines) {
            if (have == loras.end() || !have->second.count(l.key))
                bad(l.n, "[" + sec.model + ":" + sec.profile + "] names " + l.key + ", which is not one of [" +
                             sec.model + "]'s LoRAs");
            char* end = nullptr;
            errno = 0;
            const double w = std::strtod(l.value.c_str(), &end);
            if (l.value.empty() || *end || errno || !std::isfinite(w) || w == 0 || std::fabs(w) > 16)
                bad(l.n, l.key + " = " + l.value + ": a strength is a nonzero number within [-16, 16]");
            if (stack.size() >= 15) bad(l.n, "a stack has at most 15 LoRAs");
            stack.emplace_back(l.key, w);
        }
        if (sec.model == model) out.stacks[sec.profile] = std::move(stack);
    }
    if (const auto it = loras.find(model); it != loras.end())
        for (const auto& [name, v] : it->second) {
            if (v.front() == '/') out.files[name] = v;
            else if (v.find('/') != std::string::npos) out.files[name] = base + "/" + v;
            else if (lora_dir.empty())
                throw std::runtime_error(path + ": [" + model + "] " + name + " = " + v +
                                         " is a bare file name, but " + model + " has no lora-dir");
            else out.files[name] = lora_dir + "/" + v;
        }
    return out;
}

}  /* namespace rad::gen */
