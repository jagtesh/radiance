/* board.h -- the shared cross-process ledger (docs/MEMORY_PRESSURE.md §5.3, Stage 4).
 *
 * One JSON file, `board.json`, in --mem-state-dir (tmpfs, /dev/shm/radiance-mem), beside its lock
 * `board.lock`. Every engine on the card has one record on it, and every claim for memory one
 * entry in its queue. The board holds no extent detail: an arbiter fetches that live over HTTP
 * (GET /admin/mem).
 *
 * Every access is one read-modify-write under flock(LOCK_EX): open the lock, lock, read, prune,
 * mutate, write `board.json.tmp.<pid>`, rename, close. The lock is never held across a network or
 * GPU call; a holder that dies drops it with its descriptor, and the file stays whole because it
 * is only ever replaced by rename.
 *
 * Prune, on every access: engines and claims whose pid and start time no longer match /proc (a
 * reused pid has another start time), claims whose engine is gone, and temp files of dead writers.
 * A board.json that does not parse is treated as empty (logged, counted); one that parses with a
 * schema other than 2 makes open() refuse, so a mixed-build fleet never shares a ledger.
 *
 * Queue order: created_ns, then id. Claims in state `committing` hold memory they were granted
 * and have not committed yet: they are out of the queue (the next claim may arbitrate) but their
 * bytes count against everyone else's headroom (Q_t, §3.2) until the owner removes them. */
#pragma once
#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace rad::mp {

constexpr int kBoardSchema = 2;

struct BoardEngine {
    std::string token;              /* "<pid>-<starttime>" */
    int64_t     pid = 0;
    std::string identity;           /* /proc/<pid>/stat start time */
    std::string model, kind;
    int         port = 0;
    std::string state = "loading";  /* loading | warm | active | yielding | exiting */
    uint64_t    engine_epoch = 0;
    bool        runnable = false;
    int         in_flight = 0;      /* admitted + waiting requests */
    uint64_t    last_active_ns = 0;
    uint64_t    joined_ns = 0;
    int64_t     committed = 0;      /* VRAM, Σ extents */
    int64_t     parkable_slack = 0, parkable_kv_idle = 0, parkable_cond = 0, parkable_weights = 0;
    int64_t     host_pinned = 0, host_store = 0;
};

struct BoardClaim {
    std::string id;                 /* "c-<pid>-<seq>" */
    std::string token;              /* the owning engine */
    int64_t     pid = 0;
    std::string identity;
    std::string model;
    std::string tier = "vram";
    std::string why;
    int64_t     bytes = 0;
    uint64_t    created_ns = 0, deadline_ns = 0;
    std::string state = "waiting";  /* waiting | arbitrating | committing */
    std::vector<std::string> blocked_on;   /* tokens of active engines the plan needs */
    uint64_t    blocked_since_ns = 0;
    int64_t     granted = 0;
};

struct Observed {
    int64_t overhead_bytes = 0;     /* EWMA of committed-after-start minus the startup demand */
    int64_t peak_bytes = 0;
    int64_t n = 0;
};

struct BoardState {
    int         schema = kBoardSchema;
    uint64_t    epoch = 0;
    std::string device;
    std::vector<BoardEngine> engines;
    std::vector<BoardClaim>  claims;
    std::map<std::string, Observed> observed;

    const BoardEngine* engine(const std::string& token) const;
    BoardEngine*       engine(const std::string& token);
    const BoardClaim*  claim(const std::string& id) const;
    BoardClaim*        claim(const std::string& id);
    /* Claims waiting or arbitrating, in queue order (created_ns, then id). */
    std::vector<const BoardClaim*> queue() const;
    /* Σ bytes of claims in state committing, except those of engine `but_token` (Q_t of §3.2:
     * an engine's own granted claims are memory it is already committing, not someone else's). */
    int64_t committing_bytes(const std::string& but_token = std::string()) const;
};

nlohmann::ordered_json to_json(const BoardState& s);
/* False (and *why) when `j` is not a board object. A schema other than kBoardSchema is reported
 * through *schema so the caller can refuse. */
bool from_json(const nlohmann::ordered_json& j, BoardState* s, int* schema, std::string* why);

class Board {
public:
    struct Options {
        std::string dir;                /* --mem-state-dir */
        std::string proc_root = "/proc";
        std::string device;             /* recorded on first write */
    };

    /* Create the directory and check an existing board's schema. False with *err set when the
     * directory cannot be made or the board belongs to another schema. */
    bool open(const Options& o, std::string* err);
    bool opened() const { return !dir_.empty(); }

    /* One read-modify-write under the lock. `fn` returns true to write the state back (the epoch
     * is incremented then); a prune always writes. False with *err on an I/O error or a schema
     * mismatch found mid-life. */
    bool update(const std::function<bool(BoardState&)>& fn, std::string* err = nullptr);
    /* The pruned state, read under the lock (written back only when something was pruned). */
    bool read(BoardState* out, std::string* err = nullptr);
    /* The epoch of the file as it is now, read without the lock (the file is replaced by rename,
     * so a lock-free read sees a whole file). 0 when unreadable. For cheap change polling. */
    uint64_t peek_epoch() const;

    const std::string& dir() const { return dir_; }
    std::string path() const { return dir_ + "/board.json"; }
    int64_t corrupt_reads() const { return corrupt_; }
    int64_t pruned_engines() const { return pruned_engines_; }
    int64_t pruned_claims() const { return pruned_claims_; }

private:
    bool locked(const std::function<bool(BoardState&)>& fn, bool write_always, std::string* err);
    bool prune(BoardState& s) const;    /* true when anything went */
    void prune_temps() const;

    std::string dir_, proc_root_ = "/proc", device_;
    mutable int64_t corrupt_ = 0, pruned_engines_ = 0, pruned_claims_ = 0;
};

}  /* namespace rad::mp */
