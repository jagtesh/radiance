#pragma once

#include "gen/gen.h"
#include "mm/media.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace rad::gen::esrgan {

// A host runtime adapter, not a GPU implementation. The evaluator and its dependencies must
// remain alive until this adapter is destroyed. Admission belongs to the job until retirement.
class Adapter {
public:
    using Evaluate = std::function<int(const mm::FrameRGBA&, const std::atomic<bool>&,
                                       mm::FrameRGBA*, std::string*)>;
    explicit Adapter(Evaluate evaluate, size_t max_pending = 1);
    ~Adapter();
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;

    int submit(mm::FrameRGBA input, std::shared_ptr<Ticket> ticket,
               std::shared_ptr<void> admission, std::string* why);

private:
    struct Job {
        std::shared_ptr<void> admission;
        mm::FrameRGBA input;
        std::shared_ptr<Ticket> ticket;
    };
    void run();
    Evaluate evaluate_;
    size_t max_pending_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::shared_ptr<Ticket> active_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace rad::gen::esrgan
