/* pass.h -- what the engine's pass loop needs of a generator's driver.
 *
 * A generator program is driven by passes rather than token steps (abi/rad_builder.h,
 * rad_declare_generator and rad_declare_audio_generator). Each kind has its own driver, which turns
 * its requests into passes (core/gen/driver.h for images, core/gen/audio_driver.h for audio); the
 * loop that runs them on the ranks is one (Engine::gen_loop). The loop asks for the next pass,
 * runs it on every rank, copies back what the driver names and hands the pass back.
 */
#pragma once
#include "rad_core.h"

#include <vector>

namespace rad {
namespace gen {

struct IPassDriver {
    // Host-owned pass inputs copied to each rank's declared model buffers before
    // execution. Storage remains valid through done(); offsets are byte offsets.
    struct Upload {
        rad_buf buf = RAD_NULL_HANDLE;
        int64_t offset = 0, bytes = 0;
        const void* host = nullptr;
    };
    /* A device buffer the staged pass leaves for the host: `bytes` from `offset` in `buf` on
     * rank 0, copied to `host` behind the pass. Every rank holds the same values. */
    struct Readback {
        rad_buf buf   = RAD_NULL_HANDLE;
        int64_t bytes = 0;
        void*   host  = nullptr;
        int64_t offset = 0;
    };

    virtual ~IPassDriver() = default;

    /* The next pass, staged on every rank's stream, or null when there is nothing to run.
     * `step` is the engine's pass counter, carried into RadBatch::step. */
    // Host-only retirement between passes, even when the model's GPU memory is parked.
    virtual void maintenance() {}
    virtual const RadBatch* next(int step) = 0;
    virtual const RadBatch* batch_for(int rank) const = 0;
    /* The runtime LoRA slot every row of the staged pass runs with, -1 for none. */
    virtual int32_t lora_slot() const { return -1; }
    /* What the staged pass's results are, valid until done(). */
    virtual const std::vector<Readback>& readbacks() const = 0;
    virtual const std::vector<Upload>& uploads() const {
        static const std::vector<Upload> empty;
        return empty;
    }
    /* The pass has run on every rank, its streams are drained and the readbacks have landed. */
    virtual int  done() = 0;
    /* Fail every request queued or in flight, and refuse new ones. */
    virtual void shutdown(const char* why, int status) = 0;
    /* Sticky fatal status set when staging/upload fails inside next(), so gen_loop() stops
     * instead of treating nullptr as idle and retrying forever. */
    virtual int  fatal_status() const { return fatal_; }

    /* Stage 6b, the arena's per-request levels (docs/MEMORY_PRESSURE.md): the rows of the
     * largest pass any request queued or in flight still needs (exact once its conditioning is
     * known, an upper bound before), 0 with nothing to run; and the most rows the engine lets a
     * pass carry, which next() honours by building no pass larger (a request that needs more
     * waits until the cap is raised). A driver without levels needs the full plan. */
    virtual int64_t rows_needed() const { return INT64_MAX; }
    virtual void    set_rows_cap(int64_t rows) { (void)rows; }

    /* For /health, /stats and the dashboard. */
    virtual int64_t queued() const = 0;
    virtual int64_t running() const = 0;

protected:
    int fatal_ = RAD_OK;
};

}  /* namespace gen */
}  /* namespace rad */
