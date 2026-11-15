/* exec.cpp -- see exec.h. */
#include "mempress/exec.h"

#include <chrono>

namespace rad::mp {

bool JobQueue::push(Item it) {
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_ || q_.size() >= cap_) {
        refused_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    q_.push_back(std::move(it));
    n_.store(q_.size(), std::memory_order_release);
    return true;
}

bool JobQueue::post(Job j) { return push(Item{std::move(j), nullptr}); }

int JobQueue::run() {
    if (n_.load(std::memory_order_acquire) == 0) return 0;
    std::deque<Item> batch;
    {
        std::lock_guard<std::mutex> lk(mu_);
        batch.swap(q_);
        n_.store(0, std::memory_order_release);
    }
    int n = 0;
    for (Item& it : batch) {
        if (it.t) {
            std::lock_guard<std::mutex> lk(it.t->m);
            if (it.t->st == Ticket::Cancelled) continue;
            it.t->st = Ticket::Running;
        }
        try { it.job(); }
        catch (...) { failed_.fetch_add(1, std::memory_order_relaxed); }
        ++n;
        ran_.fetch_add(1, std::memory_order_relaxed);
        if (it.t) {
            std::lock_guard<std::mutex> lk(it.t->m);
            it.t->st = Ticket::Done;
            it.t->cv.notify_all();
        }
    }
    return n;
}

bool JobQueue::call(Job j, int64_t timeout_ms, const std::function<bool()>& abandon, int poll_ms) {
    auto t = std::make_shared<Ticket>();
    if (!push(Item{std::move(j), t})) return false;
    using Clock = std::chrono::steady_clock;
    const auto deadline = timeout_ms < 0 ? Clock::time_point::max() : Clock::now() + std::chrono::milliseconds(timeout_ms);
    std::unique_lock<std::mutex> lk(t->m);
    for (;;) {
        if (t->st == Ticket::Done) return true;
        if (t->st == Ticket::Cancelled) return false;
        const bool give_up = Clock::now() >= deadline || (abandon && abandon());
        if (give_up && t->st == Ticket::Queued) {
            t->st = Ticket::Cancelled;
            return false;
        }
        /* Past the deadline only a running job is left to wait for: poll at the normal pace. */
        const auto now = Clock::now();
        auto until = now + std::chrono::milliseconds(poll_ms > 0 ? poll_ms : 1);
        if (deadline > now && until > deadline) until = deadline;
        t->cv.wait_until(lk, until);
    }
}

void JobQueue::close() {
    std::deque<Item> dropped;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        dropped.swap(q_);
        n_.store(0, std::memory_order_release);
    }
    for (Item& it : dropped) {
        if (!it.t) continue;
        std::lock_guard<std::mutex> lk(it.t->m);
        if (it.t->st == Ticket::Queued) it.t->st = Ticket::Cancelled;
        it.t->cv.notify_all();
    }
}

}  /* namespace rad::mp */
