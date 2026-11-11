#include "gen/esrgan_adapter.h"

#include <exception>
#include <utility>

namespace rad::gen::esrgan {

Adapter::Adapter(Evaluate evaluate, size_t max_pending)
    : evaluate_(std::move(evaluate)), max_pending_(max_pending), worker_(&Adapter::run, this) {}

Adapter::~Adapter() {
    {
        std::lock_guard lock(mu_);
        stopping_ = true;
        if (active_) active_->cancel.store(true);
        for (auto& job : jobs_) job.ticket->cancel.store(true);
    }
    cv_.notify_one();
    worker_.join();
}

int Adapter::submit(mm::FrameRGBA input, std::shared_ptr<Ticket> ticket,
                    std::shared_ptr<void> admission, std::string* why) {
    std::lock_guard lock(mu_);
    if (!ticket || !evaluate_) {
        if (why) *why = "ESRGAN adapter is not configured";
        return RAD_E_INVAL;
    }
    if (stopping_ || jobs_.size() >= max_pending_) {
        if (why) *why = stopping_ ? "ESRGAN adapter is stopping" : "ESRGAN queue is full";
        return RAD_E_STATE;
    }
    jobs_.push_back({std::move(admission), std::move(input), std::move(ticket)});
    cv_.notify_one();
    return RAD_OK;
}

void Adapter::run() {
    for (;;) {
        Job job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            job = std::move(jobs_.front());
            jobs_.pop_front();
            active_ = job.ticket;
        }
        mm::FrameRGBA output;
        std::string why;
        int status = RAD_E_CANCELLED;
        try {
            if (!job.ticket->cancel.load())
                status = evaluate_(job.input, job.ticket->cancel, &output, &why);
            if (status == RAD_OK && job.ticket->cancel.load()) status = RAD_E_CANCELLED;
            if (status == RAD_OK) {
                Image image;
                image.w = output.w;
                image.h = output.h;
                image.ch = 4;
                image.px = std::move(output.rgba);
                job.ticket->push(std::move(image));
            }
        } catch (const std::exception& e) {
            status = RAD_E_STATE;
            why = e.what();
        } catch (...) {
            status = RAD_E_STATE;
            why = "ESRGAN evaluator failed";
        }
        if (status == RAD_E_CANCELLED && why.empty()) why = "ESRGAN cancelled";
        job.ticket->finish(status, why);
        {
            std::lock_guard lock(mu_);
            active_.reset();
        }
        // `job` and the admission hold die only after evaluation has actually retired.
    }
}

} // namespace rad::gen::esrgan
