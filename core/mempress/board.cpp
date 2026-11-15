/* board.cpp -- see board.h. */
#include "mempress/board.h"

#include "mempress/probe.h"
#include "rad_internal.h"

#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace rad::mp {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

std::string slurp(const std::string& path, bool* exists) {
    std::ifstream f(path);
    if (exists) *exists = (bool)f;
    std::stringstream s;
    s << f.rdbuf();
    return f ? s.str() : std::string();
}

template <class T> T get(const Json& j, const char* k, T def) {
    auto it = j.find(k);
    if (it == j.end() || it->is_null()) return def;
    try { return it->get<T>(); } catch (...) { return def; }
}

}  /* namespace */

/* ------------------------------------------------------------------ the state */

const BoardEngine* BoardState::engine(const std::string& token) const {
    for (const auto& e : engines) if (e.token == token) return &e;
    return nullptr;
}
BoardEngine* BoardState::engine(const std::string& token) {
    for (auto& e : engines) if (e.token == token) return &e;
    return nullptr;
}
const BoardClaim* BoardState::claim(const std::string& id) const {
    for (const auto& c : claims) if (c.id == id) return &c;
    return nullptr;
}
BoardClaim* BoardState::claim(const std::string& id) {
    for (auto& c : claims) if (c.id == id) return &c;
    return nullptr;
}

std::vector<const BoardClaim*> BoardState::queue() const {
    std::vector<const BoardClaim*> q;
    for (const auto& c : claims) if (c.state != "committing") q.push_back(&c);
    std::stable_sort(q.begin(), q.end(), [](const BoardClaim* a, const BoardClaim* b) {
        return a->created_ns != b->created_ns ? a->created_ns < b->created_ns : a->id < b->id;
    });
    return q;
}

int64_t BoardState::committing_bytes(const std::string& but_token) const {
    int64_t n = 0;
    for (const auto& c : claims)
        if (c.state == "committing" && (but_token.empty() || c.token != but_token)) n += std::max<int64_t>(c.granted, c.bytes);
    return n;
}

Json to_json(const BoardState& s) {
    Json engines = Json::array(), claims = Json::array(), observed = Json::object();
    for (const auto& e : s.engines)
        engines.push_back({{"token", e.token}, {"pid", e.pid}, {"identity", e.identity}, {"model", e.model},
                           {"kind", e.kind}, {"port", e.port}, {"state", e.state}, {"engine_epoch", e.engine_epoch},
                           {"runnable", e.runnable}, {"in_flight", e.in_flight}, {"last_active_ns", e.last_active_ns},
                           {"joined_ns", e.joined_ns},
                           {"vram", {{"committed", e.committed},
                                     {"parkable", {{"slack", e.parkable_slack}, {"kv_idle", e.parkable_kv_idle},
                                                   {"cond", e.parkable_cond}, {"weights", e.parkable_weights}}}}},
                           {"host", {{"pinned", e.host_pinned}, {"store", e.host_store}}}});
    for (const auto& c : s.claims)
        claims.push_back({{"id", c.id}, {"token", c.token}, {"pid", c.pid}, {"identity", c.identity},
                          {"model", c.model}, {"tier", c.tier}, {"why", c.why}, {"bytes", c.bytes},
                          {"created_ns", c.created_ns}, {"deadline_ns", c.deadline_ns}, {"state", c.state},
                          {"blocked_on", c.blocked_on}, {"blocked_since_ns", c.blocked_since_ns},
                          {"granted", c.granted}});
    for (const auto& [m, o] : s.observed)
        observed[m] = {{"overhead_bytes", o.overhead_bytes}, {"peak_bytes", o.peak_bytes}, {"n", o.n}};
    return {{"schema", s.schema}, {"epoch", s.epoch}, {"device", s.device}, {"engines", engines},
            {"claims", claims}, {"observed", observed}};
}

bool from_json(const Json& j, BoardState* s, int* schema, std::string* why) {
    *s = BoardState{};
    if (!j.is_object()) { if (why) *why = "not a JSON object"; return false; }
    const int sc = get<int>(j, "schema", 0);
    if (schema) *schema = sc;
    if (sc != kBoardSchema) { if (why) *why = "schema " + std::to_string(sc); return false; }
    s->schema = sc;
    s->epoch = get<uint64_t>(j, "epoch", 0);
    s->device = get<std::string>(j, "device", "");
    if (j.contains("engines") && j["engines"].is_array())
        for (const auto& x : j["engines"]) {
            if (!x.is_object()) continue;
            BoardEngine e;
            e.token = get<std::string>(x, "token", "");
            e.pid = get<int64_t>(x, "pid", 0);
            e.identity = get<std::string>(x, "identity", "");
            e.model = get<std::string>(x, "model", "");
            e.kind = get<std::string>(x, "kind", "");
            e.port = get<int>(x, "port", 0);
            e.state = get<std::string>(x, "state", "loading");
            e.engine_epoch = get<uint64_t>(x, "engine_epoch", 0);
            e.runnable = get<bool>(x, "runnable", false);
            e.in_flight = get<int>(x, "in_flight", 0);
            e.last_active_ns = get<uint64_t>(x, "last_active_ns", 0);
            e.joined_ns = get<uint64_t>(x, "joined_ns", 0);
            if (x.contains("vram") && x["vram"].is_object()) {
                const Json& v = x["vram"];
                e.committed = get<int64_t>(v, "committed", 0);
                if (v.contains("parkable") && v["parkable"].is_object()) {
                    const Json& p = v["parkable"];
                    e.parkable_slack = get<int64_t>(p, "slack", 0);
                    e.parkable_kv_idle = get<int64_t>(p, "kv_idle", 0);
                    e.parkable_cond = get<int64_t>(p, "cond", 0);
                    e.parkable_weights = get<int64_t>(p, "weights", 0);
                }
            }
            if (x.contains("host") && x["host"].is_object()) {
                e.host_pinned = get<int64_t>(x["host"], "pinned", 0);
                e.host_store = get<int64_t>(x["host"], "store", 0);
            }
            if (!e.token.empty()) s->engines.push_back(std::move(e));
        }
    if (j.contains("claims") && j["claims"].is_array())
        for (const auto& x : j["claims"]) {
            if (!x.is_object()) continue;
            BoardClaim c;
            c.id = get<std::string>(x, "id", "");
            c.token = get<std::string>(x, "token", "");
            c.pid = get<int64_t>(x, "pid", 0);
            c.identity = get<std::string>(x, "identity", "");
            c.model = get<std::string>(x, "model", "");
            c.tier = get<std::string>(x, "tier", "vram");
            c.why = get<std::string>(x, "why", "");
            c.bytes = get<int64_t>(x, "bytes", 0);
            c.created_ns = get<uint64_t>(x, "created_ns", 0);
            c.deadline_ns = get<uint64_t>(x, "deadline_ns", 0);
            c.state = get<std::string>(x, "state", "waiting");
            if (x.contains("blocked_on") && x["blocked_on"].is_array())
                for (const auto& b : x["blocked_on"]) if (b.is_string()) c.blocked_on.push_back(b.get<std::string>());
            c.blocked_since_ns = get<uint64_t>(x, "blocked_since_ns", 0);
            c.granted = get<int64_t>(x, "granted", 0);
            if (!c.id.empty()) s->claims.push_back(std::move(c));
        }
    if (j.contains("observed") && j["observed"].is_object())
        for (const auto& [m, x] : j["observed"].items()) {
            if (!x.is_object()) continue;
            Observed o;
            o.overhead_bytes = get<int64_t>(x, "overhead_bytes", 0);
            o.peak_bytes = get<int64_t>(x, "peak_bytes", 0);
            o.n = get<int64_t>(x, "n", 0);
            s->observed[m] = o;
        }
    return true;
}

/* ------------------------------------------------------------------ the file */

bool Board::open(const Options& o, std::string* err) {
    if (o.dir.empty()) { if (err) *err = "no --mem-state-dir"; return false; }
    std::error_code ec;
    fs::create_directories(o.dir, ec);
    if (!fs::is_directory(o.dir, ec)) {
        if (err) *err = "cannot create the board directory " + o.dir;
        return false;
    }
    dir_ = o.dir;
    proc_root_ = o.proc_root.empty() ? "/proc" : o.proc_root;
    device_ = o.device;
    bool exists = false;
    const std::string text = slurp(path(), &exists);
    if (exists && !text.empty()) {
        const Json j = Json::parse(text, nullptr, false);
        int schema = 0;
        BoardState s;
        if (j.is_object() && !from_json(j, &s, &schema, nullptr) && j.contains("schema")) {
            if (err) *err = "the board " + path() + " has schema " + std::to_string(schema) + ", this engine writes " +
                            std::to_string(kBoardSchema) + ": every engine on the card must be the same build (AGENTS.md)";
            dir_.clear();
            return false;
        }
    }
    return true;
}

uint64_t Board::peek_epoch() const {
    if (dir_.empty()) return 0;
    const Json j = Json::parse(slurp(path(), nullptr), nullptr, false);
    return j.is_object() ? get<uint64_t>(j, "epoch", 0) : 0;
}

void Board::prune_temps() const {
    std::error_code ec;
    const std::string prefix = "board.json.tmp.";
    for (const auto& de : fs::directory_iterator(dir_, ec)) {
        const std::string n = de.path().filename().string();
        if (n.compare(0, prefix.size(), prefix) != 0) continue;
        const int64_t pid = std::strtoll(n.c_str() + prefix.size(), nullptr, 10);
        /* Our own is replaced under the lock before anyone else can see it; a dead writer's is
         * torn and never renamed. */
        if (pid <= 0 || process_identity(pid, proc_root_).empty()) fs::remove(de.path(), ec);
    }
}

bool Board::prune(BoardState& s) const {
    bool any = false;
    std::vector<BoardEngine> keep;
    for (auto& e : s.engines) {
        if (e.pid > 0 && !e.identity.empty() && process_identity(e.pid, proc_root_) == e.identity) keep.push_back(std::move(e));
        else { any = true; ++pruned_engines_; }
    }
    s.engines = std::move(keep);
    std::vector<BoardClaim> claims;
    for (auto& c : s.claims) {
        const bool alive = c.pid > 0 && !c.identity.empty() && process_identity(c.pid, proc_root_) == c.identity;
        const bool owner = c.token.empty() || s.engine(c.token) != nullptr;
        if (alive && owner) claims.push_back(std::move(c));
        else { any = true; ++pruned_claims_; }
    }
    s.claims = std::move(claims);
    /* A claim names engines it is blocked on; drop names of engines that went. */
    for (auto& c : s.claims) {
        auto& b = c.blocked_on;
        const size_t n = b.size();
        b.erase(std::remove_if(b.begin(), b.end(), [&](const std::string& t) { return !s.engine(t); }), b.end());
        if (b.size() != n) any = true;
    }
    return any;
}

bool Board::locked(const std::function<bool(BoardState&)>& fn, bool write_always, std::string* err) {
    if (dir_.empty()) { if (err) *err = "the board is not open"; return false; }
    const int fd = ::open((dir_ + "/board.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) { if (err) *err = "cannot open " + dir_ + "/board.lock: " + std::strerror(errno); return false; }
    int rc;
    do { rc = ::flock(fd, LOCK_EX); } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
        if (err) *err = std::string("cannot lock the board: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    bool ok = true;
    BoardState s;
    bool exists = false;
    const std::string text = slurp(path(), &exists);
    bool write = write_always;
    if (exists && !text.empty()) {
        const Json j = Json::parse(text, nullptr, false);
        int schema = 0;
        std::string why;
        if (!from_json(j, &s, &schema, &why)) {
            if (j.is_object() && j.contains("schema") && schema != kBoardSchema) {
                if (err) *err = "the board has schema " + std::to_string(schema) + ", this engine writes " + std::to_string(kBoardSchema);
                ::close(fd);
                return false;
            }
            /* §11: a corrupt board is treated as empty; engines re-register. */
            ++corrupt_;
            RAD_ERR("mem: the board %s is not valid (%s); starting from an empty one", path().c_str(), why.c_str());
            s = BoardState{};
            write = true;
        }
    } else {
        write = true;
    }
    if (prune(s)) write = true;
    prune_temps();
    if (s.device.empty()) s.device = device_;
    if (fn && fn(s)) write = true;
    if (write) {
        ++s.epoch;
        const std::string tmp = path() + ".tmp." + std::to_string((long long)::getpid());
        {
            std::ofstream f(tmp, std::ios::trunc);
            f << to_json(s).dump(1) << "\n";
            f.flush();
            if (!f) ok = false;
        }
        if (ok && std::rename(tmp.c_str(), path().c_str()) != 0) ok = false;
        if (!ok) {
            std::error_code ec;
            fs::remove(tmp, ec);
            if (err) *err = "cannot write " + path() + ": " + std::strerror(errno);
        }
    }
    ::close(fd);
    return ok;
}

bool Board::update(const std::function<bool(BoardState&)>& fn, std::string* err) {
    return locked(fn, false, err);
}

bool Board::read(BoardState* out, std::string* err) {
    return locked([&](BoardState& s) { *out = s; return false; }, false, err);
}

}  /* namespace rad::mp */
