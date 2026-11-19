#include "upscale_driver.h"
#include "mempress/hostbudget.h"
#include "rad_internal.h"
#include "util/simd.h"

#include <algorithm>
#include <cstring>

namespace rad {
namespace gen {

int UpscaleDriver::init(const Program& prog, size_t n_ranks) {
    fini();
    if (!prog.is_upscale_generator() || n_ranks == 0) return RAD_E_STATE;
    decl_ = prog.upscale_gen;
    name_ = prog.ugen_name;
    n_ranks_ = n_ranks;
    const int64_t t = decl_.tile, ts = decl_.tile * decl_.scale;
    in_bytes_ = t * t * 3 * 2;
    out_bytes_ = ts * ts * 3 * 2;
    in_host_ = static_cast<uint16_t*>(mp::pin("upscale driver: tile in", in_bytes_, RAD_MEM_HOST_PINNED));
    out_host_ = static_cast<uint16_t*>(mp::pin("upscale driver: tile out", out_bytes_, RAD_MEM_HOST_PINNED));
    if (!in_host_ || !out_host_) {
        RAD_ERR("upscaler: no pinned host memory for a tile's staging (%lld + %lld bytes)",
                (long long)in_bytes_, (long long)out_bytes_);
        return RAD_E_NOMEM;
    }
    std::memset(in_host_, 0, (size_t)in_bytes_);
    out_.assign(n_ranks_, RadBatch{});
    ub_.assign(n_ranks_, RadUpscaleGenBatch{});
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = false;
    return RAD_OK;
}

void UpscaleDriver::fini() {
    shutdown("the upscaler stopped", RAD_E_STATE);
    if (in_host_) mp::unpin(in_host_, RAD_MEM_HOST_PINNED);
    if (out_host_) mp::unpin(out_host_, RAD_MEM_HOST_PINNED);
    in_host_ = nullptr;
    out_host_ = nullptr;
}

/* ================================================================== the requesting thread */
int UpscaleDriver::run_tile(std::span<const float> rgb, int w, int h,
                            const std::atomic<bool>& cancel, std::vector<float>* out,
                            std::string* why) {
    auto fail = [&](int st, const std::string& m) {
        if (why) *why = m;
        return st;
    };
    if (!out || w <= 0 || h <= 0 || w > decl_.tile || h > decl_.tile ||
        rgb.size() != (size_t)w * h * 3)
        return fail(RAD_E_SHAPE, "upscaler: a tile must be RGB of at most the declared tile");
    if (cancel.load()) return fail(RAD_E_CANCELLED, "upscale cancelled");
    Tile tile;
    tile.rgb = rgb;
    tile.w = w;
    tile.h = h;
    tile.out = out;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return closed_ || (!pending_ && !active_); });
    if (closed_) return fail(closed_status_, closed_why_);
    pending_ = &tile;
    cv_.wait(lk, [&] { return tile.status != 1; });
    if (tile.status < 0) return fail(tile.status, tile.why);
    if (why) why->clear();
    return RAD_OK;
}

void UpscaleDriver::shutdown(const char* why, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!closed_) {
        closed_ = true;
        closed_why_ = why ? why : "the upscaler is not serving";
        closed_status_ = status < 0 ? status : RAD_E_STATE;
    }
    for (Tile* t : { pending_, active_ })
        if (t && t->status == 1) {
            t->status = closed_status_;
            t->why = closed_why_;
        }
    pending_ = nullptr;
    active_ = nullptr;
    cv_.notify_all();
}

/* ================================================================== the engine thread */
const RadBatch* UpscaleDriver::next(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    up_.clear();
    rb_.clear();
    if (closed_ || !pending_ || active_) return nullptr;
    Tile& t = *pending_;
    const int64_t pitch = decl_.tile * 3;
    for (int y = 0; y < t.h; ++y) {
        const float* src = t.rgb.data() + (size_t)y * t.w * 3;
        uint16_t* dst = in_host_ + (size_t)y * pitch;
        simd::f32_to_bf16(src, dst, (int64_t)t.w * 3);
    }
    up_.push_back(Upload{ decl_.in, 0, (int64_t)t.h * pitch * 2, in_host_ });
    const int64_t opitch = decl_.tile * decl_.scale * 3;
    rb_.push_back(Readback{ decl_.out, (int64_t)t.h * decl_.scale * opitch * 2, out_host_, 0 });
    for (size_t r = 0; r < n_ranks_; ++r) {
        RadBatch& B = out_[r];
        B = RadBatch{};
        B.step = step;
        B.phase = RAD_PHASE_PREFILL;
        B.n_tok = 1;
        B.n_seq = 1;
        B.max_q_len = 1;
        B.max_q_len_prefill = 1;
        B.gen = RAD_GEN_PASS_UPSCALE;
        ub_[r] = RadUpscaleGenBatch{ t.w, t.h };
        B.ugen_b = &ub_[r];
    }
    active_ = pending_;
    pending_ = nullptr;
    return &out_[0];
}

const RadBatch* UpscaleDriver::batch_for(int rank) const {
    return rank >= 0 && (size_t)rank < out_.size() ? &out_[(size_t)rank] : nullptr;
}

int UpscaleDriver::done() {
    std::lock_guard<std::mutex> lk(mu_);
    Tile* t = active_;
    active_ = nullptr;
    if (!t) return RAD_OK;
    const int64_t s = decl_.scale, ow = t->w * s, oh = t->h * s;
    const int64_t opitch = decl_.tile * s * 3;
    t->out->resize((size_t)(ow * oh * 3));
    for (int64_t y = 0; y < oh; ++y) {
        const uint16_t* src = out_host_ + (size_t)(y * opitch);
        float* dst = t->out->data() + (size_t)(y * ow * 3);
        simd::to_f32(RAD_BF16, src, dst, ow * 3);
    }
    t->status = RAD_OK;
    cv_.notify_all();
    return RAD_OK;
}

int64_t UpscaleDriver::queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_ ? 1 : 0;
}

int64_t UpscaleDriver::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_ ? 1 : 0;
}

}  /* namespace gen */
}  /* namespace rad */
