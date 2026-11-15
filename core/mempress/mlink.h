/* mlink.h -- the engine's end of radiance manager's control socket (core/manager_protocol.h,
 * docs/MANAGER.md §7, §7.2).
 *
 * One thread reads the socket for the life of the process: answers to this engine's requests
 * (ALIVE, with the manager's pool chunks attached) and orders from the manager (RECLAIM). Requests
 * carry an id, so a save at exit and a park asking for layer room never take each other's answer.
 * A closed socket, or a parent that is no longer the manager that started this engine, makes the
 * link dead: every request then fails at once and the engine falls back (the directories for a
 * save, the files for a layer restore).
 *
 * Threads: ask() from any thread (it blocks up to its timeout); the reclaim handler runs on the
 * link's thread and must take its own locks. */
#pragma once
#include "mempress/kvsave.h"

#include <functional>
#include <memory>
#include <string>

namespace rad::mp {

class ManagerLink {
public:
    /* The link on RAD_MANAGER_FD_CONTROL, started at the first call; null when that descriptor is
     * not a socket (an engine started by hand). */
    static ManagerLink* get();

    /* Room from the manager's pool for `bytes` of `purpose` (RAD_MANAGER_PURPOSE_*): its chunks,
     * or null when it gives none, does not answer within `timeout_ms`, or is gone. */
    std::shared_ptr<ChunkList> ask(const char* purpose, int64_t bytes, int timeout_ms);

    /* The handler of RECLAIM <purpose>: gives every chunk of that purpose back (unpinned,
     * unmapped, closed) and returns their bytes. Without one, a reclaim answers 0. */
    void on_reclaim(std::function<int64_t(const std::string& purpose)> f);

    bool alive() const;

    /* One line to the manager, not waiting for anything (an EVENT, mempress/mevents.h); false when
     * the link is dead or the socket refuses it. */
    bool send(const std::string& line);

    /* Sends `line` and waits up to `timeout_ms` for the manager's answer naming `key` as its
     * second word (GRANT <key> ... / REFUSE <key> ...); "" on no answer or a dead link. */
    std::string request(const std::string& line, const std::string& key, int64_t timeout_ms);

    struct Impl;

private:
    explicit ManagerLink(Impl* impl) : impl_(impl) {}
    Impl* impl_;   /* lives for the process */
};

}  /* namespace rad::mp */
