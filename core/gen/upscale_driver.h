/* upscale_driver.h -- the upscaler's pass driver (abi/rad_builder.h, RadUpscaleGenDecl).
 *
 * An upscale request is a picture cut into tiles on the host (arch/esrgan/esrgan.h, upscale():
 * its tiling, feathering, clamping and alpha are the CPU path's, so the two paths blend alike).
 * Each tile is one pass: the requesting thread hands the tile to run_tile() and waits; the engine
 * thread's next() uploads it, packed, into the declared `in` and names `out` (packed at the
 * tile's own size) for readback; done() hands the output back and wakes the requester.
 *
 * One tile at a time: requests reach the driver through gen::esrgan::Adapter, whose single worker
 * runs them in turn, and the HTTP admission holds the rest. The driver owns no device memory: the
 * plugin's `in` and `out` are planned buffers, written and read by the pass loop
 * (IPassDriver::uploads, readbacks).
 */
#pragma once
#include "pass.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace rad {
namespace gen {

class UpscaleDriver final : public IPassDriver {
public:
    int  init(const Program& prog, size_t n_ranks);
    void fini();
    ~UpscaleDriver() override { fini(); }

    /* The bytes init() allocates on each rank's card, for the VRAM budget: none. */
    static int64_t device_bytes(const Program&) { return 0; }

    const RadUpscaleGenDecl& decl() const { return decl_; }
    const std::string& name() const { return name_; }

    /* ---------------------------------------------------------- the requesting thread */
    /* One tile of `w` x `h` RGB pixels in [0, 1], channels innermost; `out` receives its
     * (w scale) x (h scale) RGB output. Blocks until the pass has run. A tile already handed to
     * the engine runs to its end; `cancel` is read before. */
    int  run_tile(std::span<const float> rgb, int w, int h, const std::atomic<bool>& cancel,
                  std::vector<float>* out, std::string* why);
    void shutdown(const char* why, int status) override;

    /* ---------------------------------------------------------- the engine thread */
    const RadBatch* next(int step) override;
    const RadBatch* batch_for(int rank) const override;
    const std::vector<Readback>& readbacks() const override { return rb_; }
    const std::vector<Upload>& uploads() const override { return up_; }
    int  done() override;

    int64_t queued() const override;
    int64_t running() const override;

private:
    struct Tile {
        std::span<const float> rgb;
        int w = 0, h = 0;
        std::vector<float>* out = nullptr;
        int status = 1;              /* 1 waiting, then a RAD_ status */
        std::string why;
    };

    RadUpscaleGenDecl decl_{};
    std::string       name_;
    size_t            n_ranks_ = 0;

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    Tile*                   pending_ = nullptr;   /* handed in, not yet staged */
    Tile*                   active_ = nullptr;    /* staged, its pass in flight */
    bool                    closed_ = false;
    std::string             closed_why_;
    int                     closed_status_ = RAD_E_STATE;

    uint16_t* in_host_ = nullptr;    /* pinned, [tile, tile * 3] bf16 */
    uint16_t* out_host_ = nullptr;   /* pinned, [tile scale, tile scale * 3] bf16 */
    int64_t   in_bytes_ = 0, out_bytes_ = 0;

    std::vector<RadBatch>           out_;
    std::vector<RadUpscaleGenBatch> ub_;
    std::vector<Upload>             up_;
    std::vector<Readback>           rb_;
};

}  /* namespace gen */
}  /* namespace rad */
