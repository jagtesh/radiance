/* engine_gen.cpp -- a generator's loop: the driver's passes (core/gen/pass.h; driver.h for
 * images, audio_driver.h for audio, video_driver.h for video, shape_driver.h for shapes) run on the
 * ranks like token steps, one at a time, each drained before the next.
 *
 * Draining is cheap: a pass is tens to thousands of milliseconds of device work, and the next
 * pass depends only on the driver's host bookkeeping, so the wait costs the microseconds of
 * building it. Issuing ahead would need a second staging region and a commit protocol.
 */
#include "engine_priv.h"
#include "gen/pass.h"

#include <chrono>
#include <thread>

namespace rad {

/* A generator pass's kind, for the buffer probe's lines. */
static const char* pass_name(int gen) {
    switch (gen) {
    case RAD_GEN_PASS_COND:    return "cond";
    case RAD_GEN_PASS_DENOISE: return "denoise";
    case RAD_GEN_PASS_INITIALIZE: return "initialize";
    case RAD_GEN_PASS_DECODE:  return "decode";
    case RAD_GEN_PASS_PROMPT:  return "prompt";
    case RAD_GEN_PASS_FRAME:   return "frame";
    case RAD_GEN_PASS_WINDOW:  return "window";
    case RAD_GEN_PASS_VOCODE:  return "vocode";
    case RAD_GEN_PASS_VCOND:   return "vcond";
    case RAD_GEN_PASS_VSTEP:   return "vstep";
    case RAD_GEN_PASS_ADECODE: return "adecode";
    case RAD_GEN_PASS_VDECODE: return "vdecode";
    case RAD_GEN_PASS_VUPSCALE: return "vupscale";
    case RAD_GEN_PASS_VENCODE: return "vencode";
    case RAD_GEN_PASS_AENCODE: return "aencode";
    case RAD_GEN_PASS_SCOND:   return "scond";
    case RAD_GEN_PASS_SSTEP:   return "sstep";
    case RAD_GEN_PASS_SLATENT: return "slatent";
    case RAD_GEN_PASS_SQUERY:  return "squery";
    case RAD_GEN_PASS_UPSCALE: return "upscale";
    default:                   return "";
    }
}

int Engine::gen_loop() {
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("generator loop: could not bind rank 0's device");
    int step = 0, idle = 0;
    /* An error ends the driver's requests, then the loop. */
    auto stop = [&](int st) {
        gen_->shutdown("the engine stopped on an error and is not serving", st);
        return fail_loop(st);
    };
    while (!stopping_.load(std::memory_order_acquire)) {
        /* A round of the loop, idle or not: what lets a freed adapter slot cool (lora/slots.h). */
        lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
        gen_->maintenance(); // Cancelled jobs must not wait for parked GPU memory to return.
        /* Stage 6b: the arena level the live requests need, before anything is built for it. */
        gen_level_tick();
        /* Stage 6 (docs/MEMORY_PRESSURE.md §7): nothing runs while the arena, the conditioning
         * pool or layers are parked; the restore tick (mem_tick) brings them back under a claim
         * once a request waits. */
        if (mem_any_parked()) {
            step_batch_.store(nullptr, std::memory_order_release);
            mem_tick(/*quiescent=*/true);
            if (mem_any_parked()) {
                if (idle < 200) ++idle;
                std::this_thread::sleep_for(std::chrono::microseconds(idle * 50));
                continue;
            }
        }
        const RadBatch* b = gen_->next(step);
        if (!b) {
            step_batch_.store(nullptr, std::memory_order_release);
            /* A failed staging copy is not idleness: the request it was for would wait forever
             * and the engine would look healthy. Stop, so the manager restarts the worker. */
            if (const int fs = gen_->fatal_status(); fs < 0) {
                RAD_ERR("generator staging failed: %s -- the engine cannot continue",
                        rad_strerror(fs));
                return stop(fs);
            }
            /* Nothing is in flight on the card: queued memory jobs may run (§5.2). */
            mem_tick(/*quiescent=*/true);
            if (idle < 200) ++idle;
            std::this_thread::sleep_for(std::chrono::microseconds(idle * 50));
            continue;
        }
        idle = 0;
        /* A hybrid model's recurrent state: the slots a newly admitted request was granted. */
        clear_fresh_states();
        if (const int ps = prepare_release(b); ps < 0) return stop(ps);
        // External conditioning/latents enter declared buffers on the rank's
        // own stream. Check against the declaration before resolving pointers.
        if (!gen_->uploads().empty()) for (auto& rk : ranks_) {
            if (const int ds = rad_dev_set(rk->device); ds < 0) return stop(ds);
            for (const auto& u : gen_->uploads()) {
                if (u.bytes == 0) continue;
                if (!u.buf || u.buf >= rk->program.buffers.size() || !u.host ||
                    u.offset < 0 || u.bytes < 0) return stop(RAD_E_INVAL);
                const auto& buffer = rk->program.buffers[u.buf];
                if (u.offset > buffer.bytes || u.bytes > buffer.bytes - u.offset)
                    return stop(RAD_E_SHAPE);
                auto* dst = static_cast<char*>(rk->ctx.buf_ptr(u.buf));
                if (!dst) return stop(RAD_E_STATE);
                if (const int us = rad_memcpy_async(dst + u.offset, u.host, u.bytes, rk->ctx.stream()); us < 0)
                    return stop(us);
            }
        }
        if (const int ds = rad_dev_set(ranks_[0]->device); ds < 0) return stop(ds);
        for (auto& rk : ranks_) rk->ctx.set_gen_lora_slot(gen_->lora_slot());
        issue_what_.store(kIssueModel, std::memory_order_release);
        step_batch_.store(b, std::memory_order_release);
        barrier_->arrive_and_wait();      /* release the ranks */
        barrier_->arrive_and_wait();      /* wait for them */
        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("generator pass %d failed: %s -- the engine cannot continue", step,
                    rad_strerror(st));
            return stop(st);
        }
        /* What the pass leaves for the host (an image, a window's samples, the frames' status),
         * copied behind it on rank 0's stream; every rank holds the same values. */
        for (const gen::IPassDriver::Readback& r : gen_->readbacks()) {
            if (st < 0 || r.bytes == 0) continue;
            const auto& buffers = ranks_[0]->program.buffers;
            if (!r.buf || r.buf >= buffers.size() || !r.host || r.offset < 0 || r.bytes < 0)
                return stop(RAD_E_INVAL);
            const auto& buffer = buffers[r.buf];
            if (r.offset > buffer.bytes || r.bytes > buffer.bytes - r.offset)
                return stop(RAD_E_SHAPE);
            const auto* src = static_cast<const char*>(ranks_[0]->ctx.buf_ptr(r.buf));
            if (!src) {
                RAD_ERR("the generator's output buffer '%s' was declared but never planned",
                        ranks_[0]->program.buffers[r.buf].name.c_str());
                return stop(RAD_E_STATE);
            }
            st = rad_memcpy_async(r.host, src + r.offset, r.bytes, ranks_[0]->ctx.stream());
        }
        for (auto& rk : ranks_)
            if (st >= 0) st = rad_stream_sync(rk->ctx.stream());
        if (st < 0) {
            RAD_ERR("generator pass %d: the device failed: %s", step, rad_strerror(st));
            return stop(st);
        }
        dump_buffers(ranks_[0]->ctx, step, pass_name(b->gen));
        gen_->done();
        /* Between passes: accounting only, no park (a render's arena and conditioning are in use,
         * and there is no mid-render pause: orders are answered 409 active, §7). */
        mem_tick(/*quiescent=*/false);
        ++step;
    }
    return RAD_OK;
}

}  /* namespace rad */
