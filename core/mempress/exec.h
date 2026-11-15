/* exec.h -- work marshalled onto the engine's loop thread (docs/MEMORY_PRESSURE.md §5.2).
 *
 * Only the loop thread changes an extent's state or touches the objects behind it (I8): the KV
 * manager, the prefix cache, VMem ranges (not thread-safe, device.h). Any other thread that needs
 * one of them posts a job here, and Engine::mem_tick() runs the queue between steps. This
 * generalises Engine::memory_control_tick's single pending slot into a FIFO.
 *
 * Stage 2 posts the /admin/memory control (still one at a time, its 409 kept until Stage 4 removes
 * it) and the fresh accounting /admin/mem asks for. Executors (Stage 3 on) post parks and
 * restores. */
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>

namespace rad::mp {

class JobQueue {
public:
    using Job = std::function<void()>;

    /* At most `cap` jobs wait at once (--mem-job-queue); a post beyond it is refused. */
    explicit JobQueue(size_t cap) : cap_(cap ? cap : 1) {}
    ~JobQueue() { close(); }
    JobQueue(const JobQueue&) = delete;
    JobQueue& operator=(const JobQueue&) = delete;

    /* Queue a job. False when the queue is full or closed: the job will never run. */
    bool post(Job j);

    /* Loop thread: run the jobs queued before this call, oldest first, and return how many ran.
     * A job posted while these run waits for the next call, so one tick does bounded work. Cheap
     * when nothing is queued (one atomic load). A job that throws is counted and dropped. */
    int run();

    /* Any thread but the loop: queue `j` and wait for it to finish. `timeout_ms` < 0 waits for
     * as long as it takes. While waiting, `abandon` (when given) is polled every `poll_ms`; when
     * it returns true, or the timeout passes, a job that has not started is cancelled and never
     * runs, and call() returns false. A job already running is always waited for, since it may
     * use the caller's references. False also when post() refuses. */
    bool call(Job j, int64_t timeout_ms, const std::function<bool()>& abandon = {}, int poll_ms = 100);

    /* Refuse new jobs and cancel the queued ones (their callers get false). */
    void close();

    size_t  pending() const { return n_.load(std::memory_order_acquire); }
    int64_t ran() const { return ran_.load(std::memory_order_relaxed); }
    int64_t refused() const { return refused_.load(std::memory_order_relaxed); }
    int64_t failed() const { return failed_.load(std::memory_order_relaxed); }
    size_t  capacity() const { return cap_; }

private:
    struct Ticket {
        enum State { Queued, Running, Done, Cancelled };
        std::mutex m;
        std::condition_variable cv;
        State st = Queued;
    };
    struct Item { Job job; std::shared_ptr<Ticket> t; };
    bool push(Item it);

    const size_t cap_;
    mutable std::mutex mu_;
    std::deque<Item> q_;
    bool closed_ = false;
    std::atomic<size_t>  n_{0};
    std::atomic<int64_t> ran_{0}, refused_{0}, failed_{0};
};

}  /* namespace rad::mp */
