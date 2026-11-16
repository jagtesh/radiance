/* stop_signal_test -- the engine's stop signals against the save at exit, with real signals on a
 * real process (audit 2026-11-16 §3.1, C32).
 *
 * Each case forks a child that installs the engine's own handlers (rad::stopsig::install, what
 * Engine::serve calls), waits for the stop, and writes a real save (mp::SaveWriter into memfd
 * chunks, the manager's hot cache layout) inside the engine's SaveScope. The parent sends SIGTERM
 * as radiance manager does, then again while the child drains or saves, and reads the chunks back
 * as the next start would (mp::SavedFile::open_chunks). No model, no card. */
#include "mempress/kvsave.h"
#include "rad_test.h"
#include "util/stop_signal.h"

#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace rad;

namespace {

const uint64_t kChunk = 1 << 20;
const int kChunks = 2;
const int kEntries = 8;

mp::SaveIdentity ident() {
    mp::SaveIdentity id;
    id.served = "stop-signal";
    id.lineage = "feedfacefeedface";
    id.layout = "v1 arch=test";
    id.entry_bytes = 40000;
    id.block_tokens = 16;
    return id;
}

std::vector<char> blob(int seed) {
    std::vector<char> v((size_t)ident().entry_bytes);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (char)((i * 131 + (size_t)seed * 7919) ^ (i >> 7));
    return v;
}

std::shared_ptr<mp::ChunkList> chunks_of(const int* fds) {
    std::vector<int> d;
    for (int i = 0; i < kChunks; ++i) d.push_back(::dup(fds[i]));
    return std::make_shared<mp::ChunkList>(d, kChunk);
}

struct Child {
    pid_t pid = -1;
    int   from = -1;        /* the child's progress, one byte a step */
    int   fds[kChunks] = { -1, -1 };
};

void say(int fd, char c) { (void)!::write(fd, &c, 1); }

bool hear(int fd, char want, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        char c = 0;
        const ssize_t n = ::read(fd, &c, 1);
        if (n == 1 && c == want) return true;
        if (n == 0) return false;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) return false;
        if (n < 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

/* The child: the engine's stop sequence around a real save. `drain_ms`: how long its requests take
 * to drain after the stop is asked; `gap_ms`: between records; `hard_ms`: the save's bound;
 * `hang_after`: records after which the save stops making progress (-1: never). */
Child spawn(int drain_ms, int gap_ms, int64_t hard_ms, int hang_after) {
    Child c;
    for (int i = 0; i < kChunks; ++i) {
        c.fds[i] = ::memfd_create("stop-signal-chunk", 0);
        if (c.fds[i] < 0 || ::ftruncate(c.fds[i], (off_t)kChunk) != 0) return c;
    }
    int p[2];
    if (::pipe(p) != 0) return c;
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::close(p[0]);
        stopsig::install();
        say(p[1], 'r');                                   /* ready: serving */
        while (!stopsig::signalled()) ::usleep(1000);
        say(p[1], 'd');                                   /* draining */
        ::usleep((useconds_t)drain_ms * 1000);
        int rc = 3;
        {
            stopsig::SaveScope saving(hard_ms);
            say(p[1], 's');                               /* saving */
            mp::SaveWriter w;
            std::string why;
            std::vector<mp::SavedEntryMeta> em;
            std::vector<mp::SavedSnapMeta> sm;
            std::vector<std::vector<char>> keep;
            bool ok = w.open_chunks(chunks_of(c.fds), "the test's chunks", &why);
            for (int i = 0; ok && i < kEntries; ++i) {
                if (i == hang_after) {
                    (void)w.drain();
                    say(p[1], 'h');                       /* hung */
                    for (;;) ::pause();
                }
                keep.push_back(blob(i));
                mp::SavedEntryMeta m;
                ok = w.add(keep.back().data(), (uint64_t)keep.back().size(), &m.off, &m.sum);
                m.key = BlockHash{ (uint64_t)i + 1, 9 };
                if (i > 0) m.parent = BlockHash{ (uint64_t)i, 9 };
                m.depth = (uint32_t)i;
                m.bytes = (uint64_t)keep.back().size();
                for (int t = 0; t < 16; ++t) m.tokens.push_back(i * 100 + t);
                em.push_back(m);
                if (i == 1) say(p[1], 'm');               /* mid-save: two records in */
                ::usleep((useconds_t)gap_ms * 1000);
            }
            ok = ok && w.finish(ident(), em, sm, &why);
            rc = ok ? 0 : 4;
        }
        say(p[1], 'e');                                   /* the save is over: teardown */
        ::usleep(50 * 1000);
        ::_exit(rc);
    }
    ::close(p[1]);
    ::fcntl(p[0], F_SETFL, ::fcntl(p[0], F_GETFL) | O_NONBLOCK);
    c.pid = pid;
    c.from = p[0];
    return c;
}

/* Waits for the child at most `timeout_ms`; SIGKILLs it past that (and says so with -1). */
int reap(Child& c, int timeout_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    int st = 0;
    for (;;) {
        const pid_t r = ::waitpid(c.pid, &st, WNOHANG);
        if (r == c.pid) return st;
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) {
            ::kill(c.pid, SIGKILL);
            ::waitpid(c.pid, &st, 0);
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

/* What the next start finds in the chunks: the entries that read back whole, or -1 when the save
 * is refused (not complete). */
int adoptable(const Child& c) {
    std::vector<mp::SavedEntryMeta> em;
    std::vector<mp::SavedSnapMeta> sm;
    bool mismatch = false;
    std::string why;
    auto f = mp::SavedFile::open_chunks(chunks_of(c.fds), "the test's chunks", ident(), &em, &sm, &mismatch, &why);
    if (!f) return -1;
    int good = 0;
    for (size_t i = 0; i < em.size(); ++i) {
        std::vector<char> got((size_t)ident().entry_bytes);
        if (f->read(em[i].off, em[i].bytes, em[i].sum, got.data(), &why) && got == blob((int)i)) ++good;
    }
    return good;
}

void done(Child& c) {
    for (int fd : c.fds) if (fd >= 0) ::close(fd);
    if (c.from >= 0) ::close(c.from);
}

std::string how(int st) {
    if (st == -1) return "still running at the deadline (killed by the test)";
    if (WIFSIGNALED(st)) return "killed by signal " + std::to_string(WTERMSIG(st));
    return "exited " + std::to_string(WEXITSTATUS(st));
}

}  /* namespace */

/* The live failure (11-16 01:42): "SIGTERM to 621139" twice, "exited (signal 15)", no save. */
TEST(a_second_sigterm_during_the_exit_save_does_not_kill_the_save) {
    Child c = spawn(0, 60, 20000, -1);
    REQUIRE(c.pid > 0);
    REQUIRE(hear(c.from, 'r', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    REQUIRE(hear(c.from, 'm', 5000));                 /* two records written, six to go */
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);            /* a second stop cause, mid-save */
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);            /* and a third */
    const int st = reap(c, 20000);
    fprintf(stderr, "    the saving process: %s\n", how(st).c_str());
    CHECK(st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 0);
    CHECK_EQ(adoptable(c), kEntries);
    done(c);
}

/* The same second SIGTERM while the engine still drains its requests, before the save began: it
 * used to die there with nothing saved at all. */
TEST(a_second_sigterm_while_draining_does_not_cost_the_save) {
    Child c = spawn(400, 5, 20000, -1);
    REQUIRE(c.pid > 0);
    REQUIRE(hear(c.from, 'r', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    REQUIRE(hear(c.from, 'd', 5000));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    const int st = reap(c, 20000);
    fprintf(stderr, "    the draining process: %s\n", how(st).c_str());
    CHECK(st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == 0);
    CHECK_EQ(adoptable(c), kEntries);
    done(c);
}

/* The other half: repeated SIGTERMs are ignored, so the save itself is bounded. A save that stops
 * making progress ends the process on its own (status 75, not a signal) inside its bound, and what
 * it left is refused by the next start: an interrupted save is never adopted as complete. */
TEST(a_save_past_its_bound_ends_the_process_and_leaves_nothing_adoptable) {
    Child c = spawn(0, 5, 400, 3);
    REQUIRE(c.pid > 0);
    REQUIRE(hear(c.from, 'r', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    REQUIRE(hear(c.from, 'h', 5000));                 /* three records in, then it hangs */
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    const auto t0 = std::chrono::steady_clock::now();
    const int st = reap(c, 5000);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "    the hung save: %s after %lld ms\n", how(st).c_str(), (long long)ms);
    CHECK(st != -1 && WIFEXITED(st) && WEXITSTATUS(st) == stopsig::kSaveTimeoutExit);
    CHECK(ms < 3000);
    CHECK_EQ(adoptable(c), -1);
    done(c);
}

/* Guard (passes before the fix too): a save cut by SIGKILL, the manager's last resort, is refused
 * by the next start whatever was written. */
TEST(a_save_cut_by_sigkill_is_refused_by_the_next_start) {
    Child c = spawn(0, 60, 20000, -1);
    REQUIRE(c.pid > 0);
    REQUIRE(hear(c.from, 'r', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGTERM), 0);
    REQUIRE(hear(c.from, 'm', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGKILL), 0);
    const int st = reap(c, 5000);
    CHECK(st != -1 && WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL);
    CHECK_EQ(adoptable(c), -1);
    done(c);
}

/* Guard (passes before the fix too): once the save is over a repeated signal may end the process
 * at once, and an operator's second Ctrl-C still kills an engine that is not saving. */
TEST(a_second_sigint_outside_the_save_still_kills) {
    Child c = spawn(2000, 5, 20000, -1);
    REQUIRE(c.pid > 0);
    REQUIRE(hear(c.from, 'r', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGINT), 0);
    REQUIRE(hear(c.from, 'd', 5000));
    REQUIRE_EQ(::kill(c.pid, SIGINT), 0);
    const int st = reap(c, 1500);
    CHECK(st != -1 && WIFSIGNALED(st) && WTERMSIG(st) == SIGINT);
    done(c);
}

RAD_TEST_MAIN()
