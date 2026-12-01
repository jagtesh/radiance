/* driver.cpp -- the image generator's pass driver (driver.h). */
#include "driver.h"
#include "experiment.h"
#include "experiment_store.h"
#include "latent_stage.h"

#include <nlohmann/json.hpp>
#include "mempress/hostbudget.h"
#include "mm/imaging.h"
#include "qwen_comfy_schedule.h"
#include "qwen_torch_noise.h"
#include "rad_plugin.h"
#include "sched/mem_iface.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>

namespace rad {
namespace gen {

namespace {

constexpr int64_t kAlign = 256;

/* Upper bound on a reference picture's latent tokens: its area plus slack for rounding its sides
 * to the size multiple. */
int64_t ref_tokens_max(const RadGeneratorDecl& d) {
    const int64_t s2 = d.latent_scale * d.latent_scale;
    return (d.ref_area + s2 - 1) / s2 * 11 / 10 + 64;
}

struct Sizes {
    int64_t T = 0, S = 0, EP = 0, PD = 0, R = 0, P = 0, PX = 0, NT = 0, NB = 0, AX = 0;
    bool    joint = false;
};

/* Several modes share one staging: sized for the largest conditioning, pictures and second
 * tokenizer of any. */
RadGeneratorDecl sizing_decl(const Program& prog) {
    RadGeneratorDecl d = prog.generator;
    for (const RadGeneratorDecl& m : prog.gen_modes) {
        d.cond_rows = std::max(d.cond_rows, m.cond_rows);
        d.max_refs = std::max(d.max_refs, m.max_refs);
        d.ref_area = std::max(d.ref_area, m.ref_area);
        d.aux_max_tokens = std::max(d.aux_max_tokens, m.aux_max_tokens);
        if (m.aux_tokens) d.aux_tokens = 1;
    }
    return d;
}

Sizes sizes_of(const Program& prog, int64_t block_size) {
    const RadGeneratorDecl dd = sizing_decl(prog);
    const RadGeneratorDecl& d = dd;
    Sizes z;
    z.T  = prog.ctx.max_tok;
    z.S  = prog.ctx.max_seqs;
    z.EP = prog.encoder.modalities ? prog.ctx.max_enc_patches : 0;
    z.PD = prog.encoder.modalities ? prog.encoder.patch_dim : 0;
    z.R  = d.max_refs;
    z.joint = d.layout == RAD_GEN_LAYOUT_JOINT_STEP;
    /* The longest conditioning: in the joint layout, the declared bound (its rows ride in the
     * step, which the step size bounds anyway). */
    z.P  = z.joint ? std::min(d.cond_rows, z.T) : z.T + z.R * ref_tokens_max(d);
    const int64_t s2 = d.latent_scale * d.latent_scale;
    z.PX = z.R * (ref_tokens_max(d) * s2) + d.max_tokens * s2;
    z.NT = d.max_tokens;
    z.NB = block_size > 0 ? (z.P + block_size - 1) / block_size : 0;
    z.AX = d.aux_tokens ? d.aux_max_tokens : 0;
    return z;
}

/* Region offsets and sizes, in order, and the total. Shared by the allocation and the VRAM budget
 * so the two always agree. */
int64_t carve(const Sizes& z, int64_t pixel_ch, int64_t (*bytes)[2], int n) {
    const int64_t I = 4, H = 2;
    const int64_t rope_rows = std::max(z.P, z.T);
    const int64_t J = z.joint ? 1 : 0;   /* the joint layout's regions, empty otherwise */
    const int64_t want[][2] = {
        { 0, z.T * I },                 /* R_TOK */
        { 0, z.T * I },                 /* R_POS */
        { 0, 3 * z.T * I },             /* R_ROPE */
        { 0, (z.S + 1) * I },           /* R_CU */
        { 0, z.T * I },                 /* R_MMROW */
        { 0, z.EP * z.PD * H },         /* R_ENCPIX */
        { 0, 4 * z.EP * I },            /* R_ENCCRD */
        { 0, (z.R + 2) * I },           /* R_ENCCU */
        { 0, rope_rows * I },           /* R_SRC: a COND's rows, or a joint DENOISE's */
        { 0, 3 * rope_rows * I },       /* R_GROPE */
        { 0, (12 * z.R + 24) * I },     /* R_SEG: offsets; per segment a {0, length} pair and a start; per picture a {0, tokens} pair */
        { 0, z.P * I },                 /* R_SLOT */
        { 0, z.PX * pixel_ch * H },     /* R_PX */
        { 0, z.NT * 4 },                /* R_MASK */
        { 0, z.S * 4 },                 /* R_SIG */
        { 0, z.S * 4 },                 /* R_SIGN */
        { 0, z.S * 4 },                 /* R_CFG */
        { 0, z.S * I },                 /* R_PAIR */
        { 0, z.S * I },                 /* R_LANE */
        { 0, z.S * I },                 /* R_FLAGS */
        { 0, 2 * z.S * 4 },             /* R_SEED */
        { 0, z.S * z.NB * I },          /* R_BT */
        { 0, z.S * I },                 /* R_USED */
        { 0, J * 4 * rope_rows * 4 },   /* R_ROPEF */
        { 0, J * (z.S + 1) * I },       /* R_ICU */
        { 0, J * z.T * I },             /* R_IROWS */
        { 0, J * (3 * z.S + 1) * I },   /* R_MCU */
        { 0, J * 2 * I },               /* R_VCU */
        { 0, J * z.T * I },             /* R_MROWS */
        { 0, J * z.T * I },             /* R_MSRC */
        { 0, J * 3 * (z.S + 1) * I },   /* R_MCCU */
        { 0, J * 4 * z.T * 4 },         /* R_MROPE */
        { 0, (z.AX ? z.AX + 2 : 0) * I },  /* R_AUX: a COND's {0, n} and second-tokenizer ids */
        { 0, z.S * 4 },                 /* R_SIGP */
        { 0, z.S * 4 },                 /* R_TSTEP */
        { 0, z.S * I },                 /* R_SAMP */
        { 0, z.S * I },                 /* R_STEPI */
        { 0, 2 * z.S * 4 },             /* R_SIZE */
    };
    int64_t off = 0;
    for (int r = 0; r < n; ++r) {
        bytes[r][0] = off;
        bytes[r][1] = want[r][1];
        off = align_up(off + want[r][1], kAlign);
    }
    return off;
}

}  /* namespace */

int64_t Driver::device_bytes(const Program& prog) {
    if (!prog.is_generator()) return 0;
    const bool joint = prog.generator.layout == RAD_GEN_LAYOUT_JOINT_STEP;
    if (!joint && prog.kv_groups.size() < 2) return 0;
    const Sizes z = sizes_of(prog, joint ? 0 : prog.kv_groups[1].block_size);
    int64_t b[R_N][2];
    return carve(z, prog.generator.pixel_channels, b, R_N);
}

int Driver::init(const Program& prog, IKVManager* kv, const std::vector<RankIO>& ranks) {
    fini();
    if (!prog.is_generator()) return RAD_E_STATE;
    decl_   = prog.generator;
    model_name_ = prog.gen_str.name;
    fixed_  = prog.gen_str.sigmas;
    kv_     = kv;
    ranks_  = ranks;
    table_  = DiscreteTable{};
    /* Every declaration a mode (one for most programs). */
    modes_.clear();
    const size_t nm = std::max<size_t>(prog.gen_modes.size(), 1);
    for (size_t i = 0; i < nm; ++i) {
        Mode md;
        md.decl  = prog.gen_modes.empty() ? prog.generator : prog.gen_modes[i];
        md.name  = prog.gen_modes.empty() ? prog.gen_str.name : prog.gen_mode_str[i].name;
        md.fixed = prog.gen_modes.empty() ? prog.gen_str.sigmas : prog.gen_mode_str[i].sigmas;
        const RadGeneratorDecl& d = md.decl;
        if (d.cond_opts & ~(uint32_t)(RAD_GEN_COND_REBALANCE | RAD_GEN_COND_REBALANCE_PRESET)) {
            RAD_ERR("image generator: '%s' declares conditioning options 0x%x, and this engine knows "
                    "only RAD_GEN_COND_REBALANCE (0x%x) and its preset (0x%x)",
                    md.name.c_str(), (unsigned)d.cond_opts, (unsigned)RAD_GEN_COND_REBALANCE,
                    (unsigned)RAD_GEN_COND_REBALANCE_PRESET);
            return RAD_E_UNSUPPORTED;
        }
        if (md.discrete()) {
            std::string why;
            if (discrete_table(d, &md.table, &why) < 0) {
                RAD_ERR("image generator: %s", why.c_str());
                return RAD_E_INVAL;
            }
        }
        modes_.push_back(std::move(md));
    }
    table_ = modes_[0].table;
    /* Exactly one paged full-attention KV group, holding the conditioning; none in the joint
     * layout, where the conditioning rides in the steps. Group handles start at 1 (group 0 is the
     * null handle); the KV manager and a batch both index by handle. */
    if (joint()) {
        if (prog.kv_groups.size() > 1) {
            RAD_ERR("image generator: the joint layout keeps its conditioning in the plugin's "
                    "state, and the program declares %zu KV group(s)", prog.kv_groups.size() - 1);
            return RAD_E_UNSUPPORTED;
        }
        kv_group_ = 0;
        block_size_ = 0;
    } else if (prog.kv_groups.size() != 2 || prog.kv_groups[1].decl.kind != RAD_KV_FULL ||
               prog.kv_groups[1].block_size <= 0) {
        RAD_ERR("image generator: the program declares %zu KV group(s); the driver stages exactly "
                "one full-attention group, the conditioning's", prog.kv_groups.size() - 1);
        return RAD_E_UNSUPPORTED;
    } else {
        kv_group_   = 1;
        block_size_ = prog.kv_groups[1].block_size;
    }
    const Sizes z = sizes_of(prog, block_size_);
    max_tok_   = z.T;
    max_seqs_  = z.S;
    max_enc_   = z.EP;
    patch_dim_ = z.PD;
    max_rows_  = z.P;
    max_px_    = z.PX;
    store_rows_ = 0;
    for (Mode& md : modes_) {
        md.max_rows = z.joint ? std::min(md.decl.cond_rows, z.T) : z.P;
        store_rows_ = std::max(store_rows_, md.decl.cond_rows);
    }
    max_blocks_ = z.NB;
    int64_t b[R_N][2];
    bytes_ = carve(z, decl_.pixel_channels, b, R_N);
    for (int r = 0; r < R_N; ++r) { reg_[r].off = b[r][0]; reg_[r].bytes = b[r][1]; reg_[r].used = 0; }

    host_ = static_cast<char*>(mp::pin("image driver: host", bytes_, RAD_MEM_HOST_PINNED));
    img_bytes_ = decl_.max_tokens * decl_.latent_scale * decl_.latent_scale * decl_.pixel_channels;
    /* A plugin whose decoder upscales declares a larger image_out; the host copy holds all of it. */
    if (decl_.image_out && decl_.image_out < prog.buffers.size())
        img_bytes_ = std::max<int64_t>(img_bytes_, prog.buffers[decl_.image_out].bytes);
    img_host_ = mp::pin("image driver: img_host", img_bytes_, RAD_MEM_HOST_PINNED);
    if (!host_ || !img_host_) {
        RAD_ERR("image generator: no pinned host memory for the pass staging (%lld + %lld bytes)",
                (long long)bytes_, (long long)img_bytes_);
        return RAD_E_NOMEM;
    }
    std::memset(host_, 0, (size_t)bytes_);
    dev_.assign(ranks_.size(), nullptr);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RAD_TRY(rad_dev_set(ranks_[r].device));
        dev_[r] = rad_dev_alloc(bytes_, RAD_MEM_DEVICE);
        if (!dev_[r]) {
            RAD_ERR("image generator: rank %zu has no room for the pass staging (%lld bytes)", r,
                    (long long)bytes_);
            return RAD_E_NOMEM;
        }
    }
    if (!ranks_.empty()) RAD_TRY(rad_dev_set(ranks_[0].device));
    out_.assign(ranks_.size(), RadBatch{});
    gout_.assign(ranks_.size(), RadGenBatch{});
    kout_.assign(ranks_.size(), RadKVGroupBatch{});
    lanes_.assign((size_t)decl_.max_lanes, Lane{});
    free_lanes_.clear();
    for (int64_t i = decl_.max_lanes - 1; i >= 0; --i) free_lanes_.push_back((int32_t)i);
    return RAD_OK;
}

void Driver::fini() {
    detail_conditioning_.reset();
    auxiliary_.reset();
    for (Mode& md : modes_) { md.krea.reset(); md.edit.reset(); md.kroma.reset(); }
    uploads_.clear();
    external_cond_ = external_refs_ = external_decode_ = external_state_ = external_preview_ = 0;
    for (size_t r = 0; r < dev_.size(); ++r)
        if (dev_[r]) {
            if (r < ranks_.size()) rad_dev_set(ranks_[r].device);
            rad_dev_free(dev_[r], RAD_MEM_DEVICE);
        }
    dev_.clear();
    if (!ranks_.empty()) rad_dev_set(ranks_[0].device);
    if (host_) mp::unpin(host_, RAD_MEM_HOST_PINNED);
    if (img_host_) mp::unpin(img_host_, RAD_MEM_HOST_PINNED);
    host_ = nullptr;
    img_host_ = nullptr;
}

int Driver::enable_auxiliary(const Program& p, std::unique_ptr<qwen::AuxiliaryPipeline> pipeline) {
    if (!pipeline || joint() || decl_.latent_channels != 64 || decl_.latent_scale != 16 ||
        decl_.pixel_channels != 4) return RAD_E_UNSUPPORTED;
    auto find = [&](const char* name, int64_t width, int64_t rows) -> rad_buf {
        for (size_t i = 1; i < p.buffers.size(); ++i) {
            const auto& b = p.buffers[i];
            if (b.name == name && b.decl.dtype == RAD_BF16 && b.decl.rank == 2 &&
                b.decl.shape[1] == width && b.decl.shape[0] >= rows) return rad_buf(i);
        }
        return 0;
    };
    external_preview_ = find("lat_preview", 64, decl_.max_tokens * decl_.max_lanes);
    external_cond_ = find("te.x",4096,max_tok_);
    external_refs_ = find("ref_lat",64,1);
    external_decode_ = find("vdec.lat",64,decl_.max_tokens);
    if (!external_cond_ || !external_refs_ || !external_decode_) return RAD_E_UNSUPPORTED;
    if (model_name_ == "qwen-image-2.1" && fixed_.empty()) {
        external_state_ = find("lat_state", 64, decl_.max_tokens * decl_.max_lanes);
        if (!external_state_ || decl_.max_lanes != 1) return RAD_E_UNSUPPORTED;
        try { (void)qwen::torch_cpu_noise(0, 1, 1); }
        catch (const std::exception&) { return RAD_E_UNSUPPORTED; }
    }
    external_ref_rows_ = p.buffers[external_refs_].decl.shape[0];
    external_decoded_.resize(size_t(decl_.max_tokens) * 64);
    auxiliary_ = std::move(pipeline);
    /* The plugin's own VAE beside the external conditioning (--image-decode local): its decoder
     * makes the picture, and its encoder, when declared, reads the reference pictures. */
    bool own_dec = false, own_enc = false;
    for (size_t i = 1; i < p.buffers.size(); ++i) {
        own_dec = own_dec || p.buffers[i].name == "vdec.t0";
        own_enc = own_enc || p.buffers[i].name == "venc.t0";
    }
    if (own_dec) local_decode_scale_ = 1;
    auxiliary_->encode_locally(own_dec && own_enc);
    return RAD_OK;
}

int Driver::enable_krea_auxiliary(const Program& p, std::unique_ptr<krea::Pipeline> pipeline,
                                  std::unique_ptr<krea::EditPipeline> edit, int mode) {
    if (mode < 0 || (size_t)mode >= modes_.size()) return RAD_E_INVAL;
    Mode& md = modes_[(size_t)mode];
    if (bool(pipeline) == bool(edit) || bool(edit) != (md.decl.max_refs > 0) ||
        md.krea || md.edit || md.kroma)
        return RAD_E_UNSUPPORTED;
    RAD_TRY(configure_krea_buffers(p, bool(edit), bool(edit), false));
    md.krea = std::move(pipeline);
    md.edit = std::move(edit);
    return RAD_OK;
}

int Driver::enable_kroma_enhance(const Program& p, std::unique_ptr<kroma_enhance::Pipeline> pipeline,
                                 int mode) {
    if (mode < 0 || (size_t)mode >= modes_.size()) return RAD_E_INVAL;
    Mode& md = modes_[(size_t)mode];
    if (!pipeline || md.decl.max_refs != 1 || md.decl.default_steps != 12 || md.discrete() ||
        !md.fixed.empty() || md.krea || md.edit || md.kroma)
        return RAD_E_UNSUPPORTED;
    RAD_TRY(configure_krea_buffers(p, true, false, true));
    md.kroma = std::move(pipeline);
    return RAD_OK;
}

/* The buffers the external pipelines read and write, found once each: several modes add what
 * theirs need (an enhancement the preview latent, an edit the reference rows, text to image and
 * an edit the denormalised decode rows). */
int Driver::configure_krea_buffers(const Program& p, bool needs_state, bool needs_refs, bool needs_preview) {
    /* 64-value tokens with Krea's twelve 2560-wide taps a row, or MOSS-Image's 128-value tokens
     * with one 4096-wide state a row (text to image only). */
    const int64_t lc = decl_.latent_channels;
    const bool moss = lc == 128;
    if (!joint() || auxiliary_ || (lc != 64 && !moss) || decl_.latent_scale != 16 ||
        decl_.pixel_channels != 3 || decl_.cond_rows <= 0 ||
        (moss && (needs_state || needs_refs || needs_preview)))
        return RAD_E_UNSUPPORTED;
    auto find = [&](const char* name, int64_t width, int64_t rows) -> rad_buf {
        for (size_t i = 1; i < p.buffers.size(); ++i) {
            const auto& b = p.buffers[i];
            if (b.name == name && b.decl.dtype == RAD_BF16 && b.decl.rank == 2 &&
                b.decl.shape[1] == width && b.decl.shape[0] >= rows) return rad_buf(i);
        }
        return 0;
    };
    if (!external_state_) external_state_ = find("lat_state", lc, decl_.max_tokens * decl_.max_lanes);
    if (!external_preview_) external_preview_ = find("lat_preview", lc, decl_.max_tokens * decl_.max_lanes);
    if (!external_cond_)
        external_cond_ = moss ? find("te.taps", 4096, store_rows_) : find("te.taps", 2560, store_rows_ * 12);
    if (!external_cond_) return RAD_E_UNSUPPORTED;
    if (needs_preview) {
        if (!external_preview_) external_preview_ = find("lat_preview", lc, decl_.max_tokens * decl_.max_lanes);
        if (!external_preview_) return RAD_E_UNSUPPORTED;
    } else {
        if (!external_decode_) external_decode_ = find("vdec.lat2", lc, decl_.max_tokens);
        if (!external_decode_) return RAD_E_UNSUPPORTED;
    }
    /* The plugin's own decoder (its first image buffer) beside the external pipeline: text to
     * image decodes on the card, at the scale image_out was declared for. */
    if (!needs_preview && decl_.image_out && decl_.image_out < p.buffers.size()) {
        bool own = false;
        for (size_t i = 1; i < p.buffers.size(); ++i) own = own || p.buffers[i].name == "vdec.t0";
        const int64_t px = decl_.max_tokens * decl_.latent_scale * decl_.latent_scale * decl_.pixel_channels;
        const int64_t have = p.buffers[decl_.image_out].bytes;
        if (own) local_decode_scale_ = have >= 4 * px ? 2 : 1;
    }
    if (needs_state && !external_state_) {
        external_state_ = find("lat_state", lc, decl_.max_tokens * decl_.max_lanes);
        if (!external_state_) return RAD_E_UNSUPPORTED;
        try { (void)torch_cpu_noise_bchw(0, 16); }
        catch (const std::exception&) { return RAD_E_UNSUPPORTED; }
    }
    if (needs_refs && !external_refs_) {
        // The reference staging buffer is bounded by the declared pass size,
        // which can be smaller than the model's maximum image. Preparation and
        // batching below enforce its actual row capacity for each request.
        external_refs_ = find("dit.ref_input", 64, 1);
        if (!external_refs_) return RAD_E_UNSUPPORTED;
        external_ref_rows_ = p.buffers[external_refs_].decl.shape[0];
    }
    external_decoded_.resize(size_t(decl_.max_tokens) * lc);
    return RAD_OK;
}

int Driver::prepare_external(Job& j) {
    auto& r = *j.req;
    const Mode& M = mode_of(j);
    if (M.krea || M.edit || M.kroma) {
        if (!r.auxiliary || j.krea_ready) return RAD_OK;
        try {
            std::array<krea::ConditioningRows, 2> prepared;
            if (M.kroma) {
                if (!j.kroma_preparing.valid()) {
                    auto pipeline = M.kroma;
                    auto input = r.auxiliary;
                    auto ticket = r.ticket;
                    const int64_t bound = std::min<int64_t>(M.decl.cond_rows, max_tok_);
                    j.sigmas = kroma_enhance::sigmas(r.steps > 0 ? r.steps : M.decl.default_steps);
                    const float sigma = j.sigmas.front();
                    j.kroma_preparing = std::async(std::launch::async,
                        [pipeline,input,ticket,bound,seed=r.seed,sigma] {
                            return pipeline->prepare(input->references.front(), input->prompt,
                                                     bound, seed, sigma, ticket->cancel);
                        });
                    return 1;
                }
                if (j.kroma_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                    return 1;
                auto enhancement = j.kroma_preparing.get();
                prepared[0] = std::move(enhancement.conditioning);
                j.external_initial = std::move(enhancement.state);
            } else if (M.edit) {
                if (!j.krea_edit_preparing.valid()) {
                    auto pipeline = M.edit;
                    auto input = r.auxiliary;
                    auto ticket = r.ticket;
                    const krea::EditCanvas canvas{r.width, r.height};
                    const int64_t bound = std::min<int64_t>(M.decl.cond_rows, max_tok_);
                    j.krea_edit_preparing = std::async(std::launch::async,
                        [pipeline,input,ticket,canvas,bound] {
                            return pipeline->prepare(input->references, canvas,
                                                     input->prompt, bound, ticket->cancel,
                                                     input->identity_reference_beside);
                        });
                    return 1;
                }
                if (j.krea_edit_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                    return 1;
                auto edit = j.krea_edit_preparing.get();
                prepared = std::move(edit.conditioning);
                j.krea_reference = std::move(edit.reference);
                if (int64_t(j.krea_reference.rows.size() / 64) > external_ref_rows_)
                    throw std::invalid_argument("Krea edit reference exceeds the configured pass capacity");
                j.external_initial = krea::edit_noise(r.seed, {r.width, r.height});
                r.auxiliary->references.clear();
            } else {
                const auto& input = r.auxiliary;
                const int64_t bound = std::min<int64_t>(M.decl.cond_rows, max_tok_);
                const bool detail = r.experiment && r.experiment->detail;
                auto& cache = detail_conditioning_;
                const std::string_view negative = r.has_neg ? std::string_view(input->negative) : std::string_view{};
                if (detail && cache && !j.krea_preparing.valid() &&
                    cache->pipeline.lock() == M.krea && cache->bound == bound &&
                    cache->has_negative == r.has_neg && cache->prompt == input->prompt && cache->negative == negative) {
                    prepared = cache->rows;
                    r.experiment->result.conditioning_cache_hit = true;
                } else {
                    if (!j.krea_preparing.valid()) {
                        auto pipeline = M.krea;
                        auto ticket = r.ticket;
                        const bool has_negative = r.has_neg;
                        j.krea_preparing = std::async(std::launch::async,
                            [pipeline,input,ticket,has_negative,bound] {
                                return pipeline->prepare(input->prompt,input->negative,has_negative,
                                                         bound,ticket->cancel);
                            });
                        return 1;
                    }
                    if (j.krea_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                        return 1;
                    prepared = j.krea_preparing.get();
                    if (r.ticket->cancel.load()) return RAD_E_CANCELLED;
                    constexpr size_t max_cached_elements = (32u << 20) / sizeof(uint16_t);
                    if (detail && prepared[0].bf16.size() + prepared[1].bf16.size() <= max_cached_elements) {
                        // Rebalance can mutate every row. Store only the provider response.
                        cache = DetailConditioning{M.krea, input->prompt, std::string(negative), prepared, bound, r.has_neg};
                    }
                }
            }
            for (int i = 0; i < (r.has_neg ? 2 : 1); ++i) {
                krea::rebalance(prepared[i], r.cond_opts);
                j.external[i].count = prepared[i].tokens;
                j.external[i].bf16 = std::move(prepared[i].bf16);
            }
            r.pos.tokens.assign(size_t(j.external[0].count), 0);
            if (r.has_neg) r.neg.tokens.assign(size_t(j.external[1].count), 0);
            j.krea_ready = true;
        } catch (const std::invalid_argument& e) {
            fail_locked(j,RAD_E_INVAL,e.what()); return RAD_E_INVAL;
        } catch (const std::exception& e) {
            fail_locked(j,r.ticket->cancel.load() ? RAD_E_CANCELLED : RAD_E_IO,e.what()); return RAD_E_IO;
        }
        return RAD_OK;
    }
    if (!r.auxiliary || r.auxiliary->prepared) return RAD_OK;
    if (!auxiliary_) return RAD_E_STATE;
    try {
        auto& a = *r.auxiliary;
        if (!j.external_preparing.valid()) {
            auto pipeline = auxiliary_;
            auto input = r.auxiliary;
            auto ticket = r.ticket;
            const auto canvas = a.size_explicit || a.references.empty()
                ? std::optional<qwen::Canvas>(qwen::Canvas{r.width,r.height}) : std::nullopt;
            const bool negative = r.has_neg;
            j.external_preparing = std::async(std::launch::async,[pipeline,input,ticket,canvas,negative] {
                return pipeline->prepare(input->prompt,input->negative,input->references,canvas,
                                         negative,ticket->cancel);
            });
            return 1;
        }
        if (j.external_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return 1;
        auto prepared = j.external_preparing.get();
        if (prepared.canvas.width != r.width || prepared.canvas.height != r.height)
            throw std::invalid_argument("prepared canvas disagrees with the admitted size");
        j.external[0] = qwen::conditioning_rows(prepared,"positive",max_rows_);
        if (j.external[0].count > max_tok_) throw std::invalid_argument("external text exceeds the pass bound");
        if (r.has_neg) {
            j.external[1] = qwen::conditioning_rows(prepared,"negative",max_rows_);
            if (j.external[1].count > max_tok_) throw std::invalid_argument("external negative text exceeds the pass bound");
        }
        for (const auto& t : prepared.reference_images) {
            /* RGB F32 [1,H,W,3] in [0,1] to the encoder's bf16 RGBA in [-1,1], opaque. */
            if (t.dtype != "F32" || t.shape.size() != 4 || t.shape[3] != 3 || decl_.pixel_channels != 4)
                throw std::invalid_argument("prepared reference picture is not RGB F32");
            Pixels p;
            p.h = int32_t(t.shape[1]); p.w = int32_t(t.shape[2]);
            const size_t n = size_t(p.w) * p.h;
            if (t.data.size() != n * 3 * 4) throw std::invalid_argument("prepared reference picture is short");
            p.bf16.resize(n * 4);
            const float* rgb = reinterpret_cast<const float*>(t.data.data());
            const uint16_t one = rad_f32_to_bf16(1.0f);
            for (size_t i = 0; i < n; ++i) {
                for (int k = 0; k < 3; ++k) p.bf16[4 * i + k] = rad_f32_to_bf16(rgb[3 * i + k] * 2.0f - 1.0f);
                p.bf16[4 * i + 3] = one;
            }
            r.refs.push_back(std::move(p));
        }
        for (const auto& t : prepared.reference_latents) {
            auto rows = qwen::vae_rows_bf16(t);
            if (int64_t(j.external_refs.size()/64 + rows.size()/64) > external_ref_rows_)
                throw std::invalid_argument("reference latents exceed the native buffer capacity");
            j.external_refs.insert(j.external_refs.end(),rows.begin(),rows.end());
            Pixels p;
            const auto canvas = qwen::latent_canvas(t);
            p.w = canvas.width; p.h = canvas.height;
            r.refs.push_back(std::move(p));
        }
        r.pos.tokens.assign(size_t(j.external[0].count),0);
        if (r.has_neg) r.neg.tokens.assign(size_t(j.external[1].count),0);
        if (qwen_comfy() && !r.advance) {
            const auto noise = qwen::torch_cpu_noise(r.seed, j.h_lat, j.w_lat);
            j.external_initial.resize(noise.size());
            for (size_t i = 0; i < noise.size(); ++i)
                j.external_initial[i] = rad_f32_to_bf16(noise[i]);
        }
        a.references.clear();
        a.prepared = std::move(prepared);
    } catch (const std::invalid_argument& e) {
        fail_locked(j,RAD_E_INVAL,e.what()); return RAD_E_INVAL;
    } catch (const std::exception& e) {
        fail_locked(j,r.ticket->cancel.load() ? RAD_E_CANCELLED : RAD_E_IO,e.what()); return RAD_E_IO;
    }
    return RAD_OK;
}

namespace {

constexpr std::string_view kCheckpointMagic = "RADEXP01";

struct ExperimentCheckpoint {
    int32_t step = 0;
    uint64_t initial_seed = 0;
    std::vector<uint16_t> latent;
};

void append_le(std::vector<uint8_t>& bytes, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) bytes.push_back(uint8_t(v >> (8 * i)));
}

uint64_t read_le(const uint8_t* bytes, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v |= uint64_t(bytes[i]) << (8 * i);
    return v;
}

std::string tensor_digest(const std::vector<uint16_t>& latent) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint16_t word : latent) {
        h = (h ^ uint8_t(word)) * 0x100000001b3ull;
        h = (h ^ uint8_t(word >> 8)) * 0x100000001b3ull;
    }
    char text[25];
    std::snprintf(text, sizeof(text), "fnv1a64:%016llx", static_cast<unsigned long long>(h));
    return text;
}

std::vector<uint8_t> encode_checkpoint(const ExperimentCheckpoint& cp, const std::string& signature) {
    std::vector<uint8_t> bytes;
    bytes.reserve(24 + signature.size() + 2 * cp.latent.size());
    bytes.insert(bytes.end(), kCheckpointMagic.begin(), kCheckpointMagic.end());
    append_le(bytes, cp.step, 4);
    append_le(bytes, cp.initial_seed, 8);
    append_le(bytes, signature.size(), 4);
    bytes.insert(bytes.end(), signature.begin(), signature.end());
    for (auto v : cp.latent) append_le(bytes, v, 2);
    return bytes;
}

struct ExperimentCheckpointHeader {
    ExperimentCheckpointShape shape;
    int32_t step = 0;
    uint64_t seed = 0;
    size_t tensor_offset = 0;
};

std::optional<ExperimentCheckpointHeader> read_checkpoint_header(const std::vector<uint8_t>& bytes) {
    constexpr size_t header = 24;
    if (bytes.size() < header || !std::equal(kCheckpointMagic.begin(), kCheckpointMagic.end(), bytes.begin()))
        return std::nullopt;
    const uint64_t step = read_le(bytes.data() + 8, 4);
    const uint64_t seed = read_le(bytes.data() + 12, 8);
    const size_t signature_size = read_le(bytes.data() + 20, 4);
    if (step >= uint64_t(std::numeric_limits<int32_t>::max()) || seed > ((1ull << 53) - 1) ||
        signature_size > bytes.size() - header)
        return std::nullopt;
    const size_t tensor_offset = header + signature_size;
    const auto metadata = nlohmann::json::parse(bytes.begin() + header,
                                                bytes.begin() + tensor_offset, nullptr, false);
    if (!metadata.is_object()) return std::nullopt;
    auto positive_int = [&](const char* key) -> int32_t {
        const auto value = metadata.find(key);
        if (value == metadata.end() || !value->is_number_integer() || *value <= 0 ||
            *value > std::numeric_limits<int32_t>::max()) return 0;
        return value->get<int32_t>();
    };
    const int32_t width = positive_int("width"), height = positive_int("height");
    int32_t steps = positive_int("steps");
    if (!metadata.contains("steps")) {
        // Older checkpoints included the entire schedule and deployment metadata.
        const auto sigmas = metadata.find("sigmas");
        if (sigmas != metadata.end() && sigmas->is_array() && sigmas->size() > 1 &&
            sigmas->size() <= size_t(std::numeric_limits<int32_t>::max()))
            steps = int32_t(sigmas->size() - 1);
    }
    if (width == 0 || height == 0 || steps == 0) return std::nullopt;
    return ExperimentCheckpointHeader{{width, height, steps}, int32_t(step), seed, tensor_offset};
}

bool restore_checkpoint(const std::vector<uint8_t>& bytes, size_t elements,
                        int32_t width, int32_t height, int32_t steps, ExperimentCheckpoint& cp) {
    const auto saved = read_checkpoint_header(bytes);
    if (!saved || saved->shape.width != width || saved->shape.height != height ||
        saved->shape.steps != steps || bytes.size() - saved->tensor_offset != 2 * elements)
        return false;
    cp.step = saved->step;
    cp.initial_seed = saved->seed;
    cp.latent.resize(elements);
    for (size_t i = 0; i < elements; ++i) {
        const auto v = uint16_t(read_le(bytes.data() + saved->tensor_offset + 2 * i, 2));
        if ((v & 0x7f80u) == 0x7f80u) return false;
        cp.latent[i] = v;
    }
    return true;
}

constexpr std::array<uint8_t, 8> kDetailMagic = {'R', 'A', 'D', 'D', 'T', 'L', '1', 0};

struct DetailSaved {
    DetailRect grid;
    int completed = 0;
    uint64_t fingerprint = 0;
    std::vector<uint8_t> alpha;
    std::vector<uint16_t> clean, noisy;
};

std::vector<uint8_t> encode_detail(const ExperimentDetail& detail, const ExperimentAdvance& state) {
    const auto& g = detail.grid;
    std::vector<uint8_t> bytes(kDetailMagic.begin(), kDetailMagic.end());
    bytes.reserve(36 + detail.alpha.size() + 4 * detail.clean.size());
    for (int n : {g.x, g.y, g.width, g.height, detail.target}) append_le(bytes, n, 4);
    append_le(bytes, detail.fingerprint, 8);
    bytes.insert(bytes.end(), detail.alpha.begin(), detail.alpha.end());
    for (auto n : detail.clean) append_le(bytes, n, 2);
    for (auto n : state.input) append_le(bytes, n, 2);
    return bytes;
}

bool read_detail(const std::string& path, int canvas_w, int canvas_h, DetailSaved& saved) {
    std::vector<uint8_t> bytes;
    constexpr size_t header = 36;
    if (!read_experiment_checkpoint(path, bytes) || bytes.size() < header ||
        !std::equal(kDetailMagic.begin(), kDetailMagic.end(), bytes.begin())) return false;
    int* fields[] = {&saved.grid.x, &saved.grid.y, &saved.grid.width, &saved.grid.height, &saved.completed};
    for (size_t i = 0; i < std::size(fields); ++i) {
        const auto value = read_le(bytes.data() + 8 + 4 * i, 4);
        if (value > uint64_t(std::numeric_limits<int>::max())) return false;
        *fields[i] = int(value);
    }
    const auto& g = saved.grid;
    if (g.width <= 0 || g.height <= 0 || int64_t(g.x) + g.width > canvas_w ||
        int64_t(g.y) + g.height > canvas_h || saved.completed <= 0) return false;
    const size_t tokens = size_t(g.width) * g.height;
    if (tokens > (bytes.size() - header) / 260 || bytes.size() != header + 260 * tokens) return false;
    saved.fingerprint = read_le(bytes.data() + 28, 8);
    saved.alpha.assign(bytes.begin() + header, bytes.begin() + header + 4 * tokens);
    const auto* tensor = bytes.data() + header + 4 * tokens;
    for (auto* values : {&saved.clean, &saved.noisy}) {
        values->resize(tokens * 64);
        for (auto& v : *values) {
            v = uint16_t(read_le(tensor, 2));
            tensor += 2;
            if ((v & 0x7f80u) == 0x7f80u) return false;
        }
    }
    return true;
}

void compose_detail_layer(const DetailSaved& layer, ExperimentDetail& detail) {
    const auto& g = detail.grid;
    const auto& p = layer.grid;
    for (int y = std::max(g.y, p.y); y < std::min(g.y + g.height, p.y + p.height); ++y) {
        for (int x = std::max(g.x, p.x); x < std::min(g.x + g.width, p.x + p.width); ++x) {
            const size_t dst = (size_t(y - g.y) * g.width + x - g.x) * 64;
            const size_t src = (size_t(y - p.y) * p.width + x - p.x) * 64;
            for (size_t c = 0; c < 64; ++c) {
                const uint8_t alpha = layer.alpha[src / 16 + c % 4];
                if (alpha) detail.anchor[dst + c] = std::lerp(detail.anchor[dst + c],
                    rad_bf16_to_f32(layer.clean[src + c]), alpha / 255.0f);
            }
        }
    }
}

bool prepare_detail(Request& r, ExperimentCheckpoint& checkpoint, std::string* why) {
    auto& detail = *r.experiment->detail;
    auto& state = *r.advance;
    const int bw = r.width / 16, bh = r.height / 16;
    const auto& g = detail.grid;
    // Include bicubic taps beyond the sampler's crop to avoid local interpolation at its edges.
    const int x = std::max(0, g.x / 2 - 2), y = std::max(0, g.y / 2 - 2);
    const int cw = std::min(bw, (g.x + g.width) / 2 + 2) - x;
    const int ch = std::min(bh, (g.y + g.height) / 2 + 2) - y;
    std::vector<uint16_t> crop(size_t(cw) * ch * 64);
    for (int row = 0; row < ch; ++row)
        std::copy_n(checkpoint.latent.begin() + (size_t(y + row) * bw + x) * 64,
                    cw * 64, crop.begin() + size_t(row) * cw * 64);
    const auto resized = stage_resize(crop.data(), ch, cw, 2 * ch, 2 * cw);
    detail.anchor.resize(size_t(g.width) * g.height * 64);
    for (int row = 0; row < g.height; ++row)
        std::copy_n(resized.begin() + (size_t(g.y - 2 * y + row) * 2 * cw + g.x - 2 * x) * 64,
                    g.width * 64, detail.anchor.begin() + size_t(row) * g.width * 64);

    for (const auto& path : detail.layers) {
        DetailSaved layer;
        if (!read_detail(path, 2 * bw, 2 * bh, layer)) {
            *why = "invalid lower detail layer";
            return false;
        }
        compose_detail_layer(layer, detail);
    }
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    auto add = [&](uint64_t item) { hash = (hash ^ item) * UINT64_C(0x100000001b3); };
    for (int n : {g.x, g.y, g.width, g.height, bw, bh, detail.display_scale}) add(n);
    add(checkpoint.initial_seed);
    for (float v : detail.anchor) add(std::bit_cast<uint32_t>(v));
    for (auto alpha : detail.alpha) add(alpha);
    detail.fingerprint = hash;
    detail.seed = hash & ((1ull << 53) - 1);
    if (!detail.resume_path.empty()) {
        DetailSaved saved;
        const auto& p = saved.grid;
        if (!read_detail(detail.resume_path, 2 * bw, 2 * bh, saved) || p.x != g.x || p.y != g.y ||
            p.width != g.width || p.height != g.height || saved.fingerprint != hash || saved.alpha != detail.alpha) {
            *why = "detail resume does not match the frozen source and mask";
            return false;
        }
        detail.completed = saved.completed;
        state.input = std::move(saved.noisy);
    }
    const int64_t count = int64_t(detail.target) - detail.completed;
    if (count < 1 || count > 12) {
        *why = "detail expects 1..12 new passes after the saved prefix";
        return false;
    }
    state.initial_seed = detail.seed;
    state.sigmas.resize(size_t(count) + 1);
    for (int i = 0; i <= count; ++i) state.sigmas[i] = detail_sigma(detail.completed + i);
    const size_t elements = detail.anchor.size();
    detail.noise.resize(elements);
    detail.clean.resize(elements);
    state.output.resize(elements);
    const bool initialize = state.input.empty();
    if (initialize) state.input.resize(elements);
    uint64_t rng = detail.seed;
    for (size_t i = 0; i < elements; i += 2) {
        constexpr double unit = 1.0 / 9007199254740992.0;
        const double u = (double(stage_detail::splitmix64(rng) >> 11) + 1.0) * unit;
        const double v = double(stage_detail::splitmix64(rng) >> 11) * unit;
        const double radius = std::sqrt(-2.0 * std::log(u)), angle = 6.283185307179586 * v;
        detail.noise[i] = float(radius * std::cos(angle));
        detail.noise[i + 1] = float(radius * std::sin(angle));
    }
    if (initialize) {
        for (size_t i = 0; i < elements; ++i)
            state.input[i] = rad_f32_to_bf16(std::lerp(detail.anchor[i], detail.noise[i], state.sigmas.front()));
    }
    r.width = 16 * g.width;
    r.height = 16 * g.height;
    return true;
}

Image experiment_grid_image(int w, int h, const std::vector<float>& field,
                                const std::vector<float>& mask, float scale) {
    Image image;
    image.w = w; image.h = h; image.ch = 3;
    auto& rgb = image.px;
    rgb.resize(size_t(w) * h * 3);
    for (size_t i = 0; i < rgb.size() / 3; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float value = field.empty() ? mask[i] : 0.5f + field[i * 64 + c] * scale / 6.0f;
            rgb[i * 3 + c] = uint8_t(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
        }
    }
    return image;
}

}  // namespace

std::optional<ExperimentCheckpointShape> experiment_checkpoint_shape(const std::vector<uint8_t>& bytes) {
    const auto header = read_checkpoint_header(bytes);
    return header ? std::optional{header->shape} : std::nullopt;
}

bool Driver::supports_experiment(int mode) const {
    if (mode < 0 || size_t(mode) >= modes_.size()) return false;
    const Mode& m = modes_[size_t(mode)];
    return m.krea && !m.edit && !m.kroma && !m.discrete() && external_state_ && external_preview_;
}

std::vector<float> Driver::experiment_schedule(int mode, int32_t width, int32_t height,
                                               int32_t steps) const {
    if (!supports_experiment(mode)) return {};
    const Mode& m = modes_[size_t(mode)];
    const auto& d = m.decl;
    if (width <= 0 || height <= 0 || width % d.size_multiple || height % d.size_multiple)
        return {};
    const int64_t tokens = int64_t(width / d.latent_scale) * (height / d.latent_scale);
    if (tokens <= 0 || tokens > d.max_tokens || tokens > max_tok_) return {};
    return schedule(d, m.fixed, steps, tokens);
}

int Driver::prepare_experiment(Request& r, std::string* why) const {
    auto fail = [&](int status, const char* msg) { *why = msg; return status; };
    if (!r.experiment) return fail(RAD_E_INVAL, "no experiment request");
    if (r.n != 1 || r.variations != 1 || r.previews || r.sampler_switch_step ||
        r.sampler != RAD_GEN_SAMPLER_EULER || r.inpaint || !r.refs.empty() ||
        (r.auxiliary && !r.auxiliary->references.empty()))
        return fail(RAD_E_INVAL, "the experiment requires one unmasked flow Euler generation");
    auto sigmas = experiment_schedule(r.mode, r.width, r.height, r.steps);
    if (sigmas.size() < 2)
        return fail(RAD_E_UNSUPPORTED, "this generation mode does not support flow Euler checkpoints");
    const int w = r.width / int(decl_.latent_scale), h = r.height / int(decl_.latent_scale);
    const size_t elements = size_t(w) * h * 64;
    auto& ex = *r.experiment;
    const float finishing_sigma = sigmas[sigmas.size() - 2];
    if (ex.opening_steps != 2) {
        if (ex.opening_steps != 5 && ex.opening_steps != 6)
            return fail(RAD_E_INVAL, "opening steps must be 2, 5, or 6");
        if (sigmas.size() < 3)
            return fail(RAD_E_INVAL, "a slower opening requires at least two standard denoising steps");
        std::vector<float> expanded;
        expanded.reserve(sigmas.size() + ex.opening_steps - 2);
        for (int interval = 0; interval < 2; ++interval) {
            const int divisions = interval == 0 ? 3 : ex.opening_steps - 3;
            const double start = sigmas[interval];
            const double end = sigmas[interval + 1];
            expanded.push_back(sigmas[interval]);
            for (int k = 1; k < divisions; ++k)
                expanded.push_back(float(start + (end - start) * k / divisions));
        }
        expanded.insert(expanded.end(), sigmas.begin() + 2, sigmas.end());
        sigmas = std::move(expanded);
    }
    ex.result.steps = int(sigmas.size()) - 1;
    r.advance = std::make_shared<ExperimentAdvance>();
    auto& state = *r.advance;
    state.sigmas = std::move(sigmas);
    state.output.resize(elements);

    state.signature = nlohmann::json{{"width", r.width}, {"height", r.height},
                                     {"steps", ex.result.steps}}.dump();
    if (ex.action == ExperimentAction::Initial || ex.action == ExperimentAction::Reference) {
        state.initial_seed = r.seed;
        return RAD_OK;
    }
    ExperimentCheckpoint checkpoint;
    if (!restore_checkpoint(ex.checkpoint, elements, r.width, r.height, ex.result.steps, checkpoint))
        return fail(RAD_E_STATE, "invalid checkpoint or incompatible canvas or schedule length");
    if (ex.action == ExperimentAction::Detail) {
        if (checkpoint.step < ex.result.steps)
            return fail(RAD_E_STATE, "detail requires a finished source checkpoint");
        if (!ex.detail) return fail(RAD_E_INVAL, "missing detail parameters");
        auto& detail = *ex.detail;
        if (decl_.latent_scale != 16 || !detail_geometry(detail, r.width, r.height))
            return fail(RAD_E_INVAL, "detail selection does not fit its source");
        const int64_t tokens = int64_t(detail.grid.width) * detail.grid.height;
        const auto& d = modes_[size_t(r.mode)].decl;
        if (tokens > d.max_tokens || tokens * (r.has_neg ? 2 : 1) > max_tok_)
            return fail(RAD_E_INVAL, "detail selection and its padded context exceed the model's tile capacity");
        if (!detail_alpha(detail)) return fail(RAD_E_INVAL, "detail mask is empty");
        return prepare_detail(r, checkpoint, why) ? RAD_OK : RAD_E_STATE;
    }
    if (checkpoint.step == 0 && checkpoint.initial_seed != r.seed)
        return fail(RAD_E_INVAL, "refresh the initial noise before advancing with a different seed");
    state.step = checkpoint.step;
    state.initial_seed = checkpoint.initial_seed;
    state.input = std::move(checkpoint.latent);
    ex.result.step = state.step;
    if (state.step >= ex.result.steps) {
        // The saved latent is clean. Move it to a low positive sigma on the
        // flow interpolation before a new Euler step back to zero.
        state.refinement_sigma = std::min(finishing_sigma, 0.15f);
        if (!(state.refinement_sigma > 0))
            return fail(RAD_E_STATE, "the schedule has no positive finishing sigma");
    }
    const float sigma = state.refinement_sigma > 0 ? state.refinement_sigma : state.sigmas[size_t(state.step)];
    if (state.refinement_sigma > 0 && ex.action == ExperimentAction::Advance &&
        !experiment_refinement_noise(state.input, w, h, r.seed, state.step, sigma))
        return fail(RAD_E_INVAL, "could not generate refinement noise");
    if (!ex.noise) return RAD_OK;

    std::vector<float> field, mask;
    if (!experiment_noise_field(*ex.noise, w, h, 64, field, mask))
        return fail(RAD_E_INVAL, "invalid noise field");
    const float scale = float(ex.noise->strength) * sigma;
    ex.result.noise_sigma = sigma;
    if (ex.action == ExperimentAction::NoisePreview) {
        ex.result.preview_kind = PreviewKind::ProposedNoise;
        ex.result.preview = experiment_grid_image(w, h, field, {}, scale);
        ex.result.mask = experiment_grid_image(w, h, {}, mask, 1.0f);
        return RAD_OK;
    }
    for (size_t i = 0; i < elements; ++i) {
        const float delta = field[i] * mask[i / 64] * scale;
        if (delta == 0.0f) continue;
        state.input[i] = rad_f32_to_bf16(rad_bf16_to_f32(state.input[i]) + delta);
    }
    return RAD_OK;
}

/* ================================================================== requests */
int Driver::submit(std::unique_ptr<Request> r, std::string* why) {
    if (!r || !r->ticket) return RAD_E_INVAL;
    auto no = [&](const std::string& w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    if (r->mode < 0 || (size_t)r->mode >= modes_.size())
        return no("the request names a mode this model does not serve");
    const Mode& M = modes_[(size_t)r->mode];
    const RadGeneratorDecl& d = M.decl;
    const auto krea_edit_ = M.edit;
    const auto kroma_enhance_ = M.kroma;
    if (bool(r->auxiliary) != bool(auxiliary_ || krea_any()))
        return no("request auxiliary mode disagrees with the model");
    if (r->auxiliary && (r->inpaint || !r->refs.empty() ||
        int64_t(r->auxiliary->references.size()) > d.max_refs))
        return no("external auxiliaries require raw references, within the model bound, without a mask");
    if (qwen_comfy() &&
        (r->steps < 0 || r->steps > 200))
        return no("Qwen image steps must be 0..200");
    if (krea_edit_ && (r->auxiliary->references.empty() || r->auxiliary->references.size() > 2 ||
        r->n != 1 || r->has_neg ||
        r->cfg != 1.0f || r->steps < 0 || r->steps > 100 || r->width < 64 || r->height < 64 ||
        r->width > 1536 || r->height > 1536))
        return no("Krea identity edit requires one or two references, one output, CFG 1, and a 64..1536 canvas");
    if (kroma_enhance_) {
        const auto& sources = r->auxiliary->references;
        if (sources.size() != 1 || r->n != 1 || r->has_neg || r->cfg != 1.0f ||
            r->steps < 0 || r->steps > 100 || r->sampler != RAD_GEN_SAMPLER_EULER ||
            r->scheduler != RAD_GEN_SCHED_SIMPLE)
            return no("Kroma enhancement requires one source, one output, CFG 1 and Euler/simple");
        const auto& source = sources.front();
        if (r->auxiliary->size_explicit || source.w != r->width || source.h != r->height ||
            !kroma_enhance::valid_geometry(source.w, source.h) ||
            source.rgb.size() != size_t(source.w) * source.h * 3)
            return no("Kroma enhancement requires size auto and an unchanged source canvas");
    }
    const bool padded_patch_grid = krea_edit_ || kroma_enhance_;
    const int64_t multiple = kroma_enhance_ ? 1 : krea_edit_ ? 8 : d.size_multiple;
    if (r->width <= 0 || r->height <= 0 || r->width % multiple || r->height % multiple)
        return no("the size must be whole multiples of " + std::to_string(multiple) +
                  " pixels");
    const int64_t pad = padded_patch_grid ? d.latent_scale - 1 : 0;
    const int32_t height = kroma_enhance_ ? kroma_enhance::sample_side(r->height) : r->height;
    const int32_t width = kroma_enhance_ ? kroma_enhance::sample_side(r->width) : r->width;
    const int32_t h_lat = (height + pad) / d.latent_scale;
    const int32_t w_lat = (width + pad) / d.latent_scale;
    const int64_t tokens = int64_t(h_lat) * w_lat;
    const int nb = r->has_neg ? 2 : 1;
    if (tokens > d.max_tokens)
        return no("the image is " + std::to_string(r->width) + "x" + std::to_string(r->height) +
                  "; the largest this model makes is " + std::to_string(d.max_tokens) +
                  " latent tokens (" + std::to_string(d.max_tokens * d.latent_scale * d.latent_scale) +
                  " pixels)");
    if (tokens * nb > max_tok_)
        return no("an image of this size" + std::string(nb > 1 ? " with guidance" : "") +
                  " needs " + std::to_string(tokens * nb) + " rows a step and a step carries " +
                  std::to_string(max_tok_) + " (--max-num-batched-tokens)");
    if (r->n < 1 || r->n > d.max_lanes)
        return no("n must be 1.." + std::to_string(d.max_lanes));
    if ((int64_t)r->refs.size() > d.max_refs)
        return no("at most " + std::to_string(d.max_refs) + " pictures a request");
    for (const Branch* b : { &r->pos, &r->neg }) {
        if (b == &r->neg && !r->has_neg) continue;
        if (d.aux_tokens && (b->aux.empty() || (int64_t)b->aux.size() > d.aux_max_tokens))
            return no("the prompt is " + std::to_string(b->aux.size()) + " tokens to the "
                      "model's second tokenizer, which reads 1.." +
                      std::to_string(d.aux_max_tokens));
        if ((int64_t)b->tokens.size() > max_tok_)
            return no("the prompt is " + std::to_string(b->tokens.size()) + " tokens with its "
                      "pictures; a conditioning pass carries " + std::to_string(max_tok_));
        int64_t np = 0;
        if (b->media)
            for (const mm::Placed& p : b->media->items) np += p.item ? p.item->n_patch : 0;
        if (np > max_enc_)
            return no("the pictures are " + std::to_string(np) + " patches together and a "
                      "conditioning pass encodes " + std::to_string(max_enc_) +
                      " (--mm-max-patches)");
    }
    int64_t px = 0;
    for (const Pixels& p : r->refs) px += (int64_t)p.w * p.h;
    if (r->inpaint) px += (int64_t)r->inp_src.w * r->inp_src.h;
    if (px > max_px_) return no("the pictures are larger than the staging holds");
    if (r->inpaint && ((int64_t)r->inp_mask.size() != tokens || r->inp_src.w != r->width ||
                       r->inp_src.h != r->height))
        return no("the mask's picture is not at the size being made");
    if (r->previews < 0 || r->previews > 3) return no("partial_images must be 0..3");
    /* The Lab's advances, stages, variations and the dual sampler read and write 64-value latent
     * rows on the host; a model with another token width (MOSS-Image) runs plain generation. */
    if (decl_.latent_channels != 64 && r->auxiliary && joint() &&
        (r->experiment || r->advance || !r->stages.empty() || r->variations > 1 ||
         r->sampler_switch_step || r->inpaint))
        return no("this model serves plain text to image only");
    if (M.discrete() && (r->sampler < 0 || r->sampler >= RAD_GEN_SAMPLER_COUNT ||
                       !(d.samplers & (1u << r->sampler)) || r->scheduler < 0 ||
                       r->scheduler >= RAD_GEN_SCHED_COUNT))
        return no("the sampler or scheduler is not one this model serves");
    if (r->sampler_switch_step && (!M.krea || M.edit || M.kroma || !M.fixed.empty() ||
        r->sampler_switch_step < 1 || r->sampler_switch_step >
        (r->steps > 0 ? r->steps : d.default_steps) - 3))
        return no("dual sampling requires Krea generation and at least three finishing steps");
    if (r->variations < 1 || r->variations > 4 || !std::isfinite(r->branch_at_percent) ||
        r->branch_at_percent <= 0 || r->branch_at_percent >= 100)
        return no("variations must be 1..4 and branch_at_percent must be greater than 0 and less than 100");
    if (r->variations > 1 && (r->n != 1 || M.discrete() || !r->auxiliary ||
        !external_state_ || !external_preview_ || r->inpaint || r->sampler_switch_step ||
        !(M.krea || M.edit || M.kroma || qwen_comfy()) ||
        (r->steps > 0 ? r->steps : d.default_steps) < 2))
        return no("related variations require one lane, at least two flow Euler steps, and an auxiliary Krea/Qwen/Kroma pipeline; masks and dual samplers are not supported");
    if ((uint32_t)r->cond_opts & ~d.cond_opts)
        return no("a conditioning option (rebalance) this model does not serve");
    if (r->advance) {
        const bool restore = r->experiment && r->experiment->action == ExperimentAction::Advance;
        auto& advance = *r->advance;
        const size_t elements = size_t(tokens) * 64;
        if (advance.direction != FlowDirection::Checkpoint) {
            if (!(M.krea || qwen_comfy()) || M.edit || M.kroma || M.discrete() || !external_state_ ||
                !r->auxiliary || !r->auxiliary->references.empty() || !r->refs.empty() ||
                advance.input.size() != elements || !r->stages.empty() || r->experiment)
                return no("experimental_flow requires a full-resolution Krea or Qwen text generation");
            advance.sigmas = qwen_comfy() ? qwen::comfy_sigmas(r->steps > 0 ? r->steps : 25)
                                          : schedule(d, M.fixed, r->steps, tokens);
            if (advance.direction == FlowDirection::Invert)
                std::reverse(advance.sigmas.begin(), advance.sigmas.end());
        }
        if (r->n != 1 || r->variations != 1 || r->previews || r->sampler_switch_step ||
            r->sampler != RAD_GEN_SAMPLER_EULER || r->inpaint ||
            advance.sigmas.size() < 2 || advance.step < 0 ||
            (advance.refinement_sigma == 0 && size_t(advance.step) >= advance.sigmas.size() - 1) ||
            (restore && advance.input.size() != elements))
            return no("this boundary cannot be restored by the Krea2 flow Euler sampler");
        advance.output.resize(elements);
    }
    /* Staged resolution: the opening canvases, then the request's own from the step they end at. */
    std::vector<Job::Stage> stages;
    int32_t first_h = h_lat, first_w = w_lat;
    if (!r->stages.empty()) {
        if (!M.krea || M.edit || M.kroma || !joint() || M.discrete() || !external_state_ ||
            !external_preview_ || r->n != 1 || r->variations != 1 || r->inpaint || !r->refs.empty() ||
            r->experiment || r->advance || r->sampler_switch_step || r->sampler != RAD_GEN_SAMPLER_EULER ||
            (r->auxiliary && !r->auxiliary->references.empty()))
            return no("staged resolution requires one unmasked Krea text-to-image generation with flow Euler");
        const int32_t n_steps = r->steps > 0 ? r->steps : int32_t(d.default_steps);
        int32_t from = 0, prev_h = 0, prev_w = 0;
        for (size_t i = 0; i < r->stages.size(); ++i) {
            const auto& st = r->stages[i];
            if (st.steps < 1 || st.width <= 0 || st.height <= 0 || st.width % d.size_multiple ||
                st.height % d.size_multiple || st.width > r->width || st.height > r->height)
                return no("a stage needs at least one step and a size in whole multiples of " +
                          std::to_string(d.size_multiple) + " pixels, no larger than the image");
            const int32_t sh = int32_t(st.height / d.latent_scale), sw = int32_t(st.width / d.latent_scale);
            if (sh < prev_h || sw < prev_w) return no("stages must not shrink");
            if (i == 0) { first_h = sh; first_w = sw; }
            else stages.push_back({sh, sw, from});
            prev_h = sh; prev_w = sw;
            from += st.steps;
        }
        if (from >= n_steps) return no("the stages must leave at least one step at the full size");
        stages.push_back({h_lat, w_lat, from});
    }
    r->ticket->t_submit_ns = (int64_t)rad_mono_ns();
    std::lock_guard<std::mutex> lk(mu_);
    if (closed_) {
        if (why) *why = closed_why_;
        return closed_status_;
    }
    auto j = std::make_unique<Job>();
    j->id = next_id_++;
    j->mode = r->mode;
    j->n_branch = nb;
    j->tokens = int64_t(first_h) * first_w;
    j->h_lat = first_h;
    j->w_lat = first_w;
    j->peak_tokens = tokens;
    j->stages = std::move(stages);
    j->req = std::move(r);
    jobs_.push_back(std::move(j));
    return RAD_OK;
}

void Driver::shutdown(const char* why, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    detail_conditioning_.reset();
    closed_why_ = why ? why : "the engine stopped";
    closed_status_ = status;
    for (auto& j : jobs_) {
        j->req->ticket->cancel.store(true, std::memory_order_release);
        j->req->ticket->finish(status, closed_why_);
    }
}

int64_t Driver::queued() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const auto& j : jobs_) if (!j->admitted) ++n;
    return n;
}

int64_t Driver::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t n = 0;
    for (const auto& j : jobs_) if (j->admitted) ++n;
    return n;
}

int64_t Driver::job_rows_locked(const Job& j) const {
    if (!joint()) {
        /* JOINT_GRID: a denoising step of one image, every branch, its tokens each; a conditioning
         * pass, one branch, its rows (bounded by cond_rows until laid out); the decode, its tokens. */
        int64_t den = 0, cond = 0;
        for (int b = 0; b < j.n_branch; ++b) {
            den += j.peak_tokens;
            cond = std::max<int64_t>(cond, j.cond[b].lay.rows > 0 ? j.cond[b].lay.rows
                                                                 : std::min<int64_t>(mode_of(j).decl.cond_rows, max_tok_));
        }
        return std::min(std::max(den, cond), max_tok_);
    }
    int64_t need = 0;
    for (int b = 0; b < j.n_branch; ++b) {
        if (j.cond[b].lay.rows > 0) {
            need += peak_entry_rows(j, b);
            continue;
        }
        /* Not laid out yet: the conditioning at its bound, and an identity edit's pictures at
         * the target's grid each until the reference is prepared. */
        int64_t refs = 0;
        if (mode_of(j).edit)
            refs = j.krea_ready ? (int64_t)(j.krea_reference.rows.size() / 64)
                 : (j.req->auxiliary ? (int64_t)j.req->auxiliary->references.size() : 0) * j.tokens;
        need += j.peak_tokens + std::min<int64_t>(mode_of(j).decl.cond_rows, max_tok_) + refs;
    }
    return std::min(need, max_tok_);
}

int64_t Driver::rows_needed() const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t need = 0;
    for (const auto& j : jobs_) {
        if (j->failed || j->req->ticket->cancel.load(std::memory_order_acquire)) continue;
        if (j->admitted && j->images_done >= j->req->n * j->req->variations) continue;
        need = std::max(need, job_rows_locked(*j));
    }
    return need;
}

void Driver::set_rows_cap(int64_t rows) {
    std::lock_guard<std::mutex> lk(mu_);
    rows_cap_ = rows > 0 ? rows : INT64_MAX;
}

bool Driver::busy() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !jobs_.empty();
}

Driver::Job* Driver::job_locked(uint64_t id) {
    for (auto& j : jobs_) if (j->id == id) return j.get();
    return nullptr;
}

void Driver::release_kv_locked(Job& j) {
    for (int b = 0; b < 2; ++b)
        if (j.cond[b].have_kv) {
            kv_->free_sequence(j.cond[b].seq);
            j.cond[b].have_kv = false;
        }
}

void Driver::release_locked(Job& j) {
    release_kv_locked(j);
    for (int32_t l : j.lanes) {
        lanes_[(size_t)l] = Lane{};
        free_lanes_.push_back(l);
    }
    j.lanes.clear();
}

void Driver::fail_locked(Job& j, int status, const std::string& why) {
    j.failed = true;
    j.req->ticket->finish(status, why);
}

/* In arrival order; a request that does not fit stops the ones behind it. */
int Driver::admit_locked() {
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (j.admitted || j.failed || j.req->ticket->cancel.load()) continue;
        Request& r = *j.req;
        const Mode& M = mode_of(j);
        const RadGeneratorDecl& md = M.decl;
        if ((int64_t)free_lanes_.size() < r.n) break;
        if (r.experiment && r.experiment->action == ExperimentAction::Initial) {
            const int32_t lane = free_lanes_.back();
            free_lanes_.pop_back();
            Lane& ln = lanes_[size_t(lane)];
            ln = Lane{};
            ln.busy = true;
            ln.job_id = j.id;
            ln.seed = r.seed;
            j.lanes.push_back(lane);
            j.lane_start_ns = rad_mono_ns();
            j.admitted = true;
            continue;
        }
        if (r.auxiliary) {
            const int status = prepare_external(j);
            if (status > 0) break;
            if (status < 0) continue;
        }
        /* Build the layouts once; their length sizes the KV. */
        if (j.cond[0].lay.rows == 0) {
            j.ref_hw.clear();
            for (const Pixels& p : r.refs)
                j.ref_hw.push_back({ (int32_t)(p.h / md.latent_scale),
                                     (int32_t)(p.w / md.latent_scale) });
            int64_t step_rows = 0;
            for (int b = 0; b < j.n_branch; ++b) {
                std::string why;
                const int s = r.auxiliary && !joint()
                    ? (j.cond[b].lay = j.external[b].layout, RAD_OK) : joint()
                    ? build_joint_layout(b ? r.neg : r.pos, md.pad_multiple,
                                         md.rope_hw_scale, md.rope_text_l, j.ref_hw,
                                         &j.cond[b].lay, &why)
                    : build_layout(b ? r.neg : r.pos, md.slot_rows, j.ref_hw, &j.cond[b].lay,
                                   &why);
                if (s < 0) { fail_locked(j, s, why); break; }
                if (j.cond[b].lay.rows > M.max_rows) {
                    fail_locked(j, RAD_E_INVAL, "the conditioning is " +
                                std::to_string(j.cond[b].lay.rows) + " rows (the prompt" +
                                std::string(r.refs.empty() ? "" : " and its pictures") +
                                "); this model conditions on at most " +
                                std::to_string(M.max_rows));
                    break;
                }
                step_rows += peak_entry_rows(j, b);
            }
            if (j.failed) continue;
            if (step_rows > max_tok_) {
                fail_locked(j, RAD_E_INVAL, "an image with its conditioning needs " +
                            std::to_string(step_rows) + " rows a step and a step carries " +
                            std::to_string(max_tok_) + " (--max-num-batched-tokens)");
                continue;
            }
        }
        bool ok = true;
        for (int b = 0; b < j.n_branch && ok && !joint(); ++b) {
            Cond& c = j.cond[b];
            if (c.have_kv) continue;
            if (!kv_->can_ever_fit(c.lay.rows)) {
                fail_locked(j, RAD_E_INVAL, "the conditioning's " + std::to_string(c.lay.rows) +
                            " rows do not fit the KV cache even when it is empty");
                ok = false;
                break;
            }
            c.seq = ((uint64_t)1 << 62) | next_seq_++;
            if (kv_->add_sequence(c.seq) < 0) { ok = false; break; }
            const int s = kv_->ensure(c.seq, c.lay.rows);
            if (s < 0) {
                kv_->free_sequence(c.seq);
                ok = false;
                break;
            }
            c.have_kv = true;
        }
        if (j.failed) continue;
        if (!ok) {
            /* KV is short: release what this request took and wait. */
            release_kv_locked(j);
            break;
        }
        const bool refining = r.advance && r.advance->refinement_sigma > 0;
        if (refining) {
            j.sigmas = {r.advance->refinement_sigma, 0.0f};
        } else if (r.advance) {
            j.sigmas = r.advance->sigmas;
        } else if (qwen_comfy() && r.auxiliary) {
            // The production Qwen auxiliary workflows select Euler/simple with
            // ComfyUI's fixed ModelSamplingFlux mu, independently of image size.
            j.sigmas = qwen::comfy_sigmas(r.steps > 0 ? r.steps : 25);
        } else if (M.discrete()) {
            j.sigmas = schedule_discrete(md, M.table, r.scheduler, r.steps);
            j.tsteps.clear();
            for (float sg : j.sigmas) j.tsteps.push_back(sg > 0 ? (float)M.table.timestep(sg) : 0.0f);
        } else if (!M.kroma) {
            j.sigmas = schedule(md, M.fixed, r.steps, j.peak_tokens);
        }
        const int32_t n_steps = (int32_t)j.sigmas.size() - 1;
        if (!j.stages.empty() && j.stages.back().from >= n_steps) {
            fail_locked(j, RAD_E_INVAL, "the stages must leave at least one step at the full size");
            continue;
        }
        set_stage_geometry(j, j.h_lat, j.w_lat);
        for (int32_t i = 0; i < r.n; ++i) {
            const int32_t l = free_lanes_.back();
            free_lanes_.pop_back();
            Lane& ln = lanes_[(size_t)l];
            ln = Lane{};
            ln.busy = true;
            ln.job_id = j.id;
            ln.index = i;
            ln.seed = r.seed + (uint64_t)i;
            if (r.experiment && r.experiment->action == ExperimentAction::Advance) {
                ln.step = refining ? 0 : r.advance->step;
                if (ln.step + 1 < n_steps) ln.preview_at.push_back(ln.step + 1);
            }
            for (int32_t k = 1; k <= r.previews; ++k) {
                const int32_t at = (int32_t)((int64_t)n_steps * k / (r.previews + 1));
                if (at >= 1 && at < n_steps &&
                    (ln.preview_at.empty() || ln.preview_at.back() != at))
                    ln.preview_at.push_back(at);
            }
            /* A preview is decoded at the request's size, so only the full-size stage has them. */
            if (!j.stages.empty())
                ln.preview_at.erase(std::remove_if(ln.preview_at.begin(), ln.preview_at.end(),
                    [&](int at) { return at <= j.stages.back().from; }), ln.preview_at.end());
            j.lanes.push_back(l);
        }
        r.ticket->steps = n_steps;
        if (r.variations > 1) {
            j.split_step = std::clamp(int(std::lround(n_steps * r.branch_at_percent / 100.0f)), 1, n_steps - 1);
            j.branch_clean.resize(size_t(j.tokens * 64));
            r.ticket->shared_steps = j.split_step;
        }
        int64_t in_tok = (int64_t)r.pos.tokens.size();
        if (r.has_neg) in_tok += (int64_t)r.neg.tokens.size();
        r.ticket->in_tokens = in_tok;
        r.ticket->out_tokens = j.peak_tokens * r.n * r.variations;
        j.lane_start_ns = rad_mono_ns();
        j.admitted = true;
    }
    return RAD_OK;
}

/* The token grid the job's next passes run on, and its image positions. */
void Driver::set_stage_geometry(Job& j, int32_t h_lat, int32_t w_lat) const {
    const RadGeneratorDecl& md = mode_of(j).decl;
    j.h_lat = h_lat;
    j.w_lat = w_lat;
    j.tokens = int64_t(h_lat) * w_lat;
    for (int b = 0; b < j.n_branch; ++b) {
        Cond& c = j.cond[b];
        if (joint()) {
            c.rope_img_f.assign((size_t)(4 * j.tokens), 0.0f);
            if (md.rope_text_l == 2) centred_rope_f(j.h_lat, j.w_lat, c.rope_img_f.data(), j.tokens);
            else grid_rope_f(md.rope_hw_scale, 0.0f, j.h_lat, j.w_lat, c.rope_img_f.data(), j.tokens);
            if (j.req->experiment && j.req->experiment->detail) {
                const auto& g = j.req->experiment->detail->grid;
                for (int64_t i = 0; i < j.tokens; ++i) {
                    c.rope_img_f[j.tokens + i] += float(md.rope_hw_scale * g.y);
                    c.rope_img_f[2 * j.tokens + i] += float(md.rope_hw_scale * g.x);
                }
            }
        } else {
            c.rope_img.assign((size_t)(3 * j.tokens), 0);
            image_rope(c.lay.next_pos, j.h_lat, j.w_lat, c.rope_img.data(), j.tokens);
        }
    }
}

/* A stage boundary: the clean estimate the last pass left in `stage_clean`, resized to the next
 * canvas and re-noised to the sigma of the step about to run. Uploaded by the next denoise pass. */
void Driver::enter_next_stage(Job& j, const Lane& ln) {
    const Job::Stage next = j.stages[j.stage];
    const float sigma = j.sigmas[(size_t)ln.step];
    const uint64_t seed = j.req->seed + (uint64_t(j.stage) + 1) * UINT64_C(0x9e3779b97f4a7c15);
    j.stage_initial = stage_continue(j.stage_clean.data(), j.h_lat, j.w_lat, next.h_lat, next.w_lat,
                                     sigma, seed);
    if (j.stage_initial.empty()) {
        fail_locked(j, RAD_E_STATE, "could not resize the latent at a stage boundary");
        return;
    }
    set_stage_geometry(j, next.h_lat, next.w_lat);
    j.stage_upload = true;
    ++j.stage;
}

/* ================================================================== staging */
int Driver::upload() {
    for (size_t r = 0; r < ranks_.size(); ++r)
        for (int g = 0; g < R_N; ++g) {
            if (reg_[g].used <= 0) continue;
            const int st = rad_memcpy_async((char*)dev_[r] + reg_[g].off, host_ + reg_[g].off,
                                            reg_[g].used, ranks_[r].stream);
            if (st < 0) { fatal_ = st; return st; }
        }
    return RAD_OK;
}

void Driver::finish_batches(int64_t n_tok, int64_t n_seq, int32_t max_q, int step) {
    for (size_t r = 0; r < ranks_.size(); ++r) {
        RadBatch& B = out_[r];
        RadGenBatch& G = gout_[r];
        RadKVGroupBatch& K = kout_[r];
        const int ri = (int)r;
        B.step = step;
        B.phase = RAD_PHASE_PREFILL;
        B.n_tok = n_tok;
        B.n_seq = n_seq;
        B.max_q_len = max_q;
        B.token_ids = dptr<int32_t>(ri, R_TOK);
        B.positions = dptr<int32_t>(ri, R_POS);
        B.cu_seqlens = dptr<int32_t>(ri, R_CU);
        B.q_lens = nullptr;
        B.ctx_lens = nullptr;
        B.n_seq_decode = 0;
        B.n_tok_decode = 0;
        B.max_q_len_prefill = max_q;
        /* No rotary table and no encoder input; build_cond sets its own. */
        B.rope_pos = nullptr;
        B.rope_mixed = 0;
        B.n_mm_rows = 0;
        B.mm_rows = nullptr;
        B.enc_n_patch = 0;
        B.enc_pixels = nullptr;
        B.enc_coord = nullptr;
        B.enc_n_seg = 0;
        B.enc_cu = nullptr;
        K.group = (rad_kvgroup)kv_group_;
        K.slot_mapping = reg_[R_SLOT].used > 0 ? dptr<int32_t>(ri, R_SLOT) : nullptr;
        K.block_table = dptr<int32_t>(ri, R_BT);
        K.seqused = dptr<int32_t>(ri, R_USED);
        K.block_size = block_size_;
        K.max_blocks = max_blocks_;
        B.n_kv_groups = joint() ? 0 : 1;
        B.kv = joint() ? nullptr : &K;
        B.gen_b = &G;
        G.src = dptr<int32_t>(ri, R_SRC);
        G.rope = dptr<int32_t>(ri, R_GROPE);
        G.seg = dptr<int32_t>(ri, R_SEG);
        G.seg_h = hptr<int32_t>(R_SEG);
        G.slot_mapping = dptr<int32_t>(ri, R_SLOT);
        G.px = dptr<uint16_t>(ri, R_PX);
        G.inp_mask = dptr<float>(ri, R_MASK);
        G.sigma = dptr<float>(ri, R_SIG);
        G.sigma_next = dptr<float>(ri, R_SIGN);
        G.cfg = dptr<float>(ri, R_CFG);
        G.pair = dptr<int32_t>(ri, R_PAIR);
        G.lane = dptr<int32_t>(ri, R_LANE);
        G.lane_dh = hptr<int32_t>(R_LANE);
        G.flags = dptr<int32_t>(ri, R_FLAGS);
        G.seed = dptr<uint32_t>(ri, R_SEED);
        /* The joint layout's fields, which only the passes that use them set. */
        G.branch = 0;
        G.n_pad = 0;
        G.valid_cu = nullptr;
        G.n_img = 0;
        G.img_cu = nullptr;
        G.img_rows = nullptr;
        G.mode_cu = nullptr;
        G.rope_f = nullptr;
        G.mode_rows = nullptr;
        G.mode_src = nullptr;
        G.mode_ccu = nullptr;
        G.n_mode_h = nullptr;
        G.mode_rope_f = nullptr;
        G.n_aux = 0;
        G.aux_ids = nullptr;
        G.aux_cu = nullptr;
        G.sigma_prev = nullptr;
        G.timestep = nullptr;
        G.sampler = nullptr;
        G.step = nullptr;
        G.size_px = nullptr;
        G.entry_h = nullptr;
        G.tokens_h = nullptr;
        G.cond_opts = 0;
    }
}

/* ================================================================== the passes */
void Driver::maintenance() {
    std::lock_guard<std::mutex> lk(mu_);
    reap_locked();
}
void Driver::reap_locked() {
    poll_external_decodes();
    /* Retire finished, failed and cancelled jobs, returning their KV and lanes before admitting.
     * Safe because next() runs between passes, with nothing in flight. */
    for (auto it = jobs_.begin(); it != jobs_.end();) {
        Job& j = **it;
        const bool cancelled = j.req->ticket->cancel.load(std::memory_order_acquire);
        if (cancelled && j.external_preparing.valid() &&
            j.external_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++it; // Keep ownership/admission until the remote operation actually settles.
            continue;
        }
        if (cancelled && j.krea_preparing.valid() &&
            j.krea_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++it;
            continue;
        }
        if (cancelled && j.krea_edit_preparing.valid() &&
            j.krea_edit_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++it;
            continue;
        }
        if (cancelled && j.kroma_preparing.valid() &&
            j.kroma_preparing.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++it;
            continue;
        }
        bool decoding = false;
        for (int32_t l : j.lanes) decoding |= lanes_[size_t(l)].external_decoding.valid();
        if (decoding && (cancelled || j.failed)) { ++it; continue; }
        const bool gone = j.failed || cancelled || (j.admitted && j.images_done >= j.req->n * j.req->variations);
        if (!gone) { ++it; continue; }
        if (cancelled && !j.failed && j.images_done < j.req->n * j.req->variations)
            j.req->ticket->finish(RAD_E_CANCELLED, "the request was cancelled");
        release_locked(j);
        it = jobs_.erase(it);
    }
}

const RadBatch* Driver::next(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    pass_ = Pass{};
    uploads_.clear();
    dec_bytes_ = 0;
    rb_.clear();
    if (closed_) return nullptr;
    reap_locked();
    admit_locked();

    /* 1. A decode an image is owed. */
    for (int32_t l = 0; l < (int32_t)lanes_.size(); ++l) {
        Lane& ln = lanes_[(size_t)l];
        if (!ln.busy || ln.finished || ln.external_decoding.valid()) continue;
        if (ln.preview_due || ln.final_due) {
            const Job* j = job_locked(ln.job_id);
            if (j && j->req->ticket->cancel.load()) continue;
            if (j && j->peak_tokens > rows_cap_) continue;   /* waits for a larger arena level */
        }
        if (ln.preview_due) return build_decode(l, true, step);
        if (ln.final_due) return build_decode(l, false, step);
    }
    /* 2. A conditioning an admitted request is owed. */
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (!j.admitted || j.failed || j.req->ticket->cancel.load()) continue;
        if (j.req->experiment && j.req->experiment->action == ExperimentAction::Initial) {
            if (j.tokens <= rows_cap_) return build_initial(j, step);
            continue;
        }
        for (int b = 0; b < j.n_branch; ++b)
            if (!j.cond[b].encoded && j.cond[b].lay.rows <= rows_cap_) return build_cond(j, b, step);
    }
    /* 3. A denoise step over what is in flight, oldest request first, with the oldest one's
     * adapters: a pass runs one runtime LoRA slot in every row. */
    std::vector<int32_t> take;
    int64_t rows = 0, entries = 0, image_rows = 0, reference_rows = 0;
    int32_t lora = -2, mode = -1;
    for (auto& jp : jobs_) {
        Job& j = *jp;
        if (!j.admitted || j.failed || j.req->ticket->cancel.load()) continue;
        bool ready = true;
        for (int b = 0; b < j.n_branch; ++b) ready = ready && j.cond[b].encoded;
        if (!ready) continue;
        if (lora != -2 && j.req->lora_slot != lora) continue;
        if (mode >= 0 && j.mode != mode) continue;   /* a pass runs one mode's ops */
        const int32_t n_steps = (int32_t)j.sigmas.size() - 1;
        for (int32_t l : j.lanes) {
            const Lane& ln = lanes_[(size_t)l];
            if (ln.finished || ln.external_decoding.valid() || ln.final_due || ln.preview_due || ln.step >= n_steps) continue;
            int64_t need = 0;
            for (int b = 0; b < j.n_branch; ++b) need += entry_rows(j, b);
            if (rows + need > std::min(max_tok_, rows_cap_) || entries + j.n_branch > max_seqs_) break;
            const int64_t refs = j.krea_reference.rows.size() / 64;
            if (mode_of(j).edit && (image_rows + j.tokens > external_ref_rows_ ||
                              reference_rows + refs > external_ref_rows_)) break;
            image_rows += j.tokens;
            reference_rows += refs;
            rows += need;
            entries += j.n_branch;
            take.push_back(l);
            lora = j.req->lora_slot;
            mode = j.mode;
        }
    }
    if (take.empty()) return nullptr;
    const RadBatch* b = build_denoise(take, step);
    pass_.lora_slot = lora;
    if (b) set_pass_mode(mode);
    return b;
}

void Driver::set_pass_mode(int32_t mode) {
    pass_.mode = mode;
    for (RadGenBatch& G : gout_) G.mode = mode;
}

const RadBatch* Driver::batch_for(int rank) const {
    if (rank < 0 || (size_t)rank >= out_.size() || pass_.kind == 0) return nullptr;
    return &out_[(size_t)rank];
}

const RadBatch* Driver::build_initial(Job& j, int step) {
    for (auto& region : reg_) region.used = 0;
    const int32_t lane = j.lanes.front();
    const uint64_t seed = j.req->seed;
    auto* cu = hptr<int32_t>(R_ICU);
    cu[0] = 0;
    cu[1] = int32_t(j.tokens);
    hptr<int32_t>(R_LANE)[0] = lane;
    hptr<int32_t>(R_FLAGS)[0] = RAD_GEN_F_FIRST;
    auto* words = hptr<uint32_t>(R_SEED);
    words[0] = uint32_t(seed);
    words[1] = uint32_t(seed >> 32);
    reg_[R_ICU].used = 8;
    reg_[R_LANE].used = reg_[R_FLAGS].used = 4;
    reg_[R_SEED].used = 8;
    if (upload() < 0) return nullptr;
    finish_batches(j.tokens, 1, int32_t(j.tokens), step);
    for (size_t r = 0; r < ranks_.size(); ++r) {
        out_[r].gen = RAD_GEN_PASS_INITIALIZE;
        RadGenBatch& g = gout_[r];
        g = RadGenBatch{};
        g.n_img = j.tokens;
        g.img_cu = dptr<int32_t>(int(r), R_ICU);
        g.lane = dptr<int32_t>(int(r), R_LANE);
        g.flags = dptr<int32_t>(int(r), R_FLAGS);
        g.seed = dptr<uint32_t>(int(r), R_SEED);
    }
    auto& state = *j.req->advance;
    rb_.push_back({external_state_, j.tokens * 64 * 2, state.output.data(),
                   int64_t(lane) * decl_.max_tokens * 64 * 2});
    pass_.kind = RAD_GEN_PASS_INITIALIZE;
    pass_.job = j.id;
    pass_.lane = lane;
    set_pass_mode(j.mode);
    return &out_[0];
}

const RadBatch* Driver::build_cond(Job& j, int branch, int step) {
    for (int g = 0; g < R_N; ++g) reg_[g].used = 0;
    const Request& r = *j.req;
    const Branch& br = branch ? r.neg : r.pos;
    const Cond& c = j.cond[branch];
    /* The joint layout's padding tokens follow the prompt's; each sits at position 1 and sees
     * only the prompt (`valid_cu`), as a masked padding token does in the reference. */
    const int64_t T_valid = (int64_t)br.tokens.size();
    const int64_t T = T_valid + (joint() ? c.lay.n_pad : 0), P = c.lay.rows;

    int32_t* tok = hptr<int32_t>(R_TOK);
    int32_t* pos = hptr<int32_t>(R_POS);
    int32_t* rope = hptr<int32_t>(R_ROPE);
    std::memcpy(tok, br.tokens.data(), (size_t)T_valid * 4);
    for (int64_t i = T_valid; i < T; ++i) tok[i] = decl_.pad_token;
    for (int64_t i = 0; i < T; ++i) pos[i] = i < T_valid ? (int32_t)i : 1;
    for (int64_t i = 0; i < T; ++i) {
        int32_t p3[3] = { pos[i], pos[i], pos[i] };
        if (br.media) br.media->rope.at(i, p3);
        rope[i] = p3[0];
        rope[T + i] = p3[1];
        rope[2 * T + i] = p3[2];
    }
    int32_t* cu = hptr<int32_t>(R_CU);
    cu[0] = 0;
    cu[1] = (int32_t)T;
    reg_[R_TOK].used = reg_[R_POS].used = T * 4;
    reg_[R_ROPE].used = 3 * T * 4;
    reg_[R_CU].used = 2 * 4;

    /* Pictures for the conditioning network's encoder: every item's patches in prompt order, its
     * segments, and the prompt rows the encoder's output replaces. */
    StagedMedia sm;
    if (br.media) {
        sm = stage_media(*br.media, patch_dim_, hptr<uint16_t>(R_ENCPIX), hptr<int32_t>(R_ENCCRD),
                         hptr<int32_t>(R_ENCCU), hptr<int32_t>(R_MMROW));
        reg_[R_ENCPIX].used = sm.n_patch * patch_dim_ * 2;
        reg_[R_ENCCRD].used = 4 * sm.n_patch * 4;
        reg_[R_ENCCU].used = (sm.n_seg + 1) * 4;
        reg_[R_MMROW].used = sm.n_rows * 4;
    }

    /* The generator's sequence, run by the plugin a segment at a time: per segment, its rotary
     * positions as a dense [3, length] block, a {0, length} cu pair and its first row. */
    std::memcpy(hptr<int32_t>(R_SRC), c.lay.src.data(), (size_t)P * 4);
    const int64_t nsg = (int64_t)c.lay.bidi.size();
    int32_t* grope = hptr<int32_t>(R_GROPE);
    int32_t* segp = hptr<int32_t>(R_SEG);
    std::memcpy(segp, c.lay.seg.data(), (size_t)(nsg + 1) * 4);
    for (int64_t s = 0; s < nsg; ++s) {
        const int32_t a = c.lay.seg[(size_t)s], len = c.lay.seg[(size_t)s + 1] - a;
        /* The joint layout's positions are f32, staged whole below. */
        for (int cc = 0; cc < 3 && !joint(); ++cc)
            std::memcpy(grope + 3 * (int64_t)a + cc * (int64_t)len,
                        &c.lay.rope[(size_t)(cc * P + a)], (size_t)len * 4);
        segp[nsg + 1 + 2 * s] = 0;
        segp[nsg + 1 + 2 * s + 1] = len;
        segp[nsg + 1 + 2 * nsg + s] = a;
    }
    reg_[R_SRC].used = P * 4;
    reg_[R_GROPE].used = joint() ? 0 : 3 * P * 4;
    reg_[R_SEG].used = (4 * nsg + 1) * 4;
    static const std::vector<int32_t> no_bt;
    const std::vector<int32_t>& bt = joint() ? no_bt : kv_->block_table(c.seq, kv_group_);
    if (joint()) {
        std::memcpy(hptr<float>(R_ROPEF), c.lay.rope_f.data(), (size_t)(4 * P) * 4);
        reg_[R_ROPEF].used = 4 * P * 4;
        int32_t* vcu = hptr<int32_t>(R_VCU);
        vcu[0] = 0;
        vcu[1] = (int32_t)T_valid;
        reg_[R_VCU].used = 2 * 4;
    } else {
        int32_t* slot = hptr<int32_t>(R_SLOT);
        for (int64_t p = 0; p < P; ++p) {
            const int64_t bi = p / block_size_;
            slot[p] = bi < (int64_t)bt.size()
                          ? (int32_t)(bt[(size_t)bi] * block_size_ + p % block_size_) : -1;
        }
        reg_[R_SLOT].used = P * 4;
        int32_t* btab = hptr<int32_t>(R_BT);
        for (size_t i = 0; i < bt.size(); ++i) btab[i] = bt[i];
        reg_[R_BT].used = (int64_t)bt.size() * 4;
        hptr<int32_t>(R_USED)[0] = (int32_t)P;
        reg_[R_USED].used = 4;
    }

    /* Pictures again for the generator's own encoder, plus the inpainting source when masked.
     * Only the positive conditioning's pass writes the lanes. */
    const int64_t ch = decl_.pixel_channels;
    uint16_t* px = hptr<uint16_t>(R_PX);
    std::vector<int32_t> pxh;
    int64_t at = 0;
    bool staged = false;
    for (const Pixels& p : r.refs) {
        /* An external pipeline's references arrive as latents and carry no pixels, unless the
         * engine's own encoder reads them (AuxiliaryPipeline::encode_locally). */
        if (!p.bf16.empty()) {
            std::memcpy(px + at * ch, p.bf16.data(), (size_t)((int64_t)p.w * p.h * ch) * 2);
            staged = true;
        }
        pxh.insert(pxh.end(), { (int32_t)at, p.h, p.w });
        at += (int64_t)p.w * p.h;
    }
    const bool inp = r.inpaint && branch == 0;
    if (inp) {
        const Pixels& p = r.inp_src;
        std::memcpy(px + at * ch, p.bf16.data(), (size_t)((int64_t)p.w * p.h * ch) * 2);
        pxh.insert(pxh.end(), { (int32_t)at, p.h, p.w });
        at += (int64_t)p.w * p.h;
        std::memcpy(hptr<float>(R_MASK), r.inp_mask.data(), r.inp_mask.size() * 4);
        reg_[R_MASK].used = (int64_t)r.inp_mask.size() * 4;
    }
    reg_[R_PX].used = staged || inp ? at * ch * 2 : 0;
    /* Each picture's latent tokens as a cu pair, after the segments' arrays. */
    const int64_t npx = (int64_t)pxh.size() / 3;
    int32_t* pxcu = hptr<int32_t>(R_SEG) + 4 * nsg + 1;
    for (int64_t b = 0; b < npx; ++b) {
        pxcu[2 * b] = 0;
        pxcu[2 * b + 1] = (pxh[(size_t)(3 * b + 1)] / (int32_t)decl_.latent_scale) *
                          (pxh[(size_t)(3 * b + 2)] / (int32_t)decl_.latent_scale);
    }
    reg_[R_SEG].used = (4 * nsg + 1 + 2 * npx) * 4;
    /* The conditioning is modulated at t = 0. */
    hptr<float>(R_SIG)[0] = 0.0f;
    reg_[R_SIG].used = 4;
    /* The prompt through the second tokenizer, for a model that reads it. */
    const int64_t n_aux = decl_.aux_tokens ? (int64_t)br.aux.size() : 0;
    if (n_aux) {
        int32_t* ax = hptr<int32_t>(R_AUX);
        ax[0] = 0;
        ax[1] = (int32_t)n_aux;
        std::memcpy(ax + 2, br.aux.data(), (size_t)n_aux * 4);
        reg_[R_AUX].used = (n_aux + 2) * 4;
    }
    /* Host-side arrays the plugin reads (segment kinds, pixel blocks, lanes), owned by the driver
     * for the life of the pass. */
    host_bidi_ = c.lay.bidi;
    host_px_ = pxh;
    /* The joint layout's conditioning goes to every lane of the request. */
    host_lanes_ = inp || joint() ? j.lanes : std::vector<int32_t>{};
    /* The lanes on the device too: an op copies the inpainting latent and mask into each. */
    if (!host_lanes_.empty()) {
        std::memcpy(hptr<int32_t>(R_LANE), host_lanes_.data(), host_lanes_.size() * 4);
        reg_[R_LANE].used = (int64_t)host_lanes_.size() * 4;
    }

    if (upload() < 0) return nullptr;
    finish_batches(T, 1, (int32_t)T, step);
    for (size_t rr = 0; rr < ranks_.size(); ++rr) {
        RadBatch& B = out_[rr];
        RadGenBatch& G = gout_[rr];
        const int ri = (int)rr;
        B.max_ctx_len = (int32_t)P;
        B.rope_pos = dptr<int32_t>(ri, R_ROPE);
        B.rope_mixed = br.media ? 1 : 0;
        B.n_mm_rows = sm.n_rows;
        B.mm_rows = sm.n_rows ? dptr<int32_t>(ri, R_MMROW) : nullptr;
        B.mm_embd = nullptr;
        B.enc = 0;
        B.enc_n_patch = sm.n_patch;
        B.enc_pixels = sm.n_patch ? dptr<uint16_t>(ri, R_ENCPIX) : nullptr;
        B.enc_coord = sm.n_patch ? dptr<int32_t>(ri, R_ENCCRD) : nullptr;
        B.enc_n_seg = sm.n_seg;
        B.enc_cu = sm.n_seg ? dptr<int32_t>(ri, R_ENCCU) : nullptr;
        B.enc_max_seg = sm.max_seg;
        B.gen = RAD_GEN_PASS_COND;
        kout_[rr].block_table_pitch = (int64_t)bt.size();
        G = RadGenBatch{};
        G.rows = P;
        G.src = dptr<int32_t>(ri, R_SRC);
        G.rope = dptr<int32_t>(ri, R_GROPE);
        G.n_seg = nsg;
        G.seg = dptr<int32_t>(ri, R_SEG);
        G.seg_h = hptr<int32_t>(R_SEG);
        G.seg_bidi_h = host_bidi_.data();
        G.seg_cu = dptr<int32_t>(ri, R_SEG) + nsg + 1;
        G.seg_start = dptr<int32_t>(ri, R_SEG) + nsg + 1 + 2 * nsg;
        G.slot_mapping = dptr<int32_t>(ri, R_SLOT);
        G.n_px = (int64_t)pxh.size() / 3;
        G.px = at ? dptr<uint16_t>(ri, R_PX) : nullptr;
        G.px_h = host_px_.data();
        G.px_cu = dptr<int32_t>(ri, R_SEG) + 4 * nsg + 1;
        G.sigma = dptr<float>(ri, R_SIG);
        G.inpaint = inp ? 1 : 0;
        G.inp_mask = inp ? dptr<float>(ri, R_MASK) : nullptr;
        G.n_lane = (int64_t)host_lanes_.size();
        G.lane_h = host_lanes_.data();
        G.lane = G.n_lane ? dptr<int32_t>(ri, R_LANE) : nullptr;
        G.n_aux = n_aux;
        G.aux_cu = n_aux ? dptr<int32_t>(ri, R_AUX) : nullptr;
        G.aux_ids = n_aux ? dptr<int32_t>(ri, R_AUX) + 2 : nullptr;
        G.tokens_h = hptr<int32_t>(R_TOK);
        G.cond_opts = j.req->cond_opts;
        if (joint()) {
            B.n_kv_groups = 0;
            B.kv = nullptr;
            G.slot_mapping = nullptr;
            G.branch = branch;
            G.n_pad = c.lay.n_pad;
            G.valid_cu = dptr<int32_t>(ri, R_VCU);
            G.rope = nullptr;
            G.rope_f = dptr<float>(ri, R_ROPEF);
        }
    }
    pass_.kind = RAD_GEN_PASS_COND;
    set_pass_mode(j.mode);
    if (r.auxiliary) {
        const auto& embedding = j.external[branch].bf16;
        uploads_.push_back({external_cond_,0,int64_t(embedding.size()*2),embedding.data()});
        if (!j.external_refs.empty())
            uploads_.push_back({external_refs_,0,int64_t(j.external_refs.size()*2),j.external_refs.data()});
    }
    pass_.job = j.id;
    pass_.lora_slot = j.req->lora_slot;
    pass_.branch = branch;
    return &out_[0];
}

const RadBatch* Driver::build_denoise(const std::vector<int32_t>& take, int step) {
    for (int g = 0; g < R_N; ++g) reg_[g].used = 0;
    /* Two passes: collect the entries and their rows, then fill the per-entry arrays. */
    struct E { const Job* j; int32_t lane; int branch; };
    std::vector<E> es;
    for (int32_t l : take) {
        const Job* j = job_locked(lanes_[(size_t)l].job_id);
        if (!j) continue;
        for (int b = 0; b < j->n_branch; ++b) es.push_back({ j, l, b });
    }
    const int64_t S = (int64_t)es.size();
    int64_t n_tok = 0, n_img = 0;
    int32_t max_q = 0, max_ctx = 0;
    int64_t pitch = 1;
    for (const E& e : es) {
        const int64_t rows = entry_rows(*e.j, e.branch);
        n_tok += rows;
        n_img += e.j->tokens;
        max_q = std::max<int32_t>(max_q, (int32_t)rows);
        max_ctx = std::max<int32_t>(max_ctx, (int32_t)e.j->cond[e.branch].lay.rows);
        if (!joint())
            pitch = std::max<int64_t>(pitch, (int64_t)kv_->block_table(e.j->cond[e.branch].seq,
                                                                         kv_group_).size());
    }
    /* The joint layout's per-row arrays: each row's source, the compact image order's bounds and
     * rows, each entry's three modes, and the f32 positions. */
    int32_t* src = hptr<int32_t>(R_SRC);
    int32_t* icu = hptr<int32_t>(R_ICU);
    int32_t* irows = hptr<int32_t>(R_IROWS);
    int32_t* mcu = hptr<int32_t>(R_MCU);
    float* ropef = hptr<float>(R_ROPEF);
    int64_t img = 0, refs = 0;
    if (joint()) icu[0] = 0;
    int32_t* cu = hptr<int32_t>(R_CU);
    int32_t* pos = hptr<int32_t>(R_POS);
    int32_t* tok = hptr<int32_t>(R_TOK);
    int32_t* grope = hptr<int32_t>(R_GROPE);
    float* sig = hptr<float>(R_SIG);
    float* sign = hptr<float>(R_SIGN);
    float* cfg = hptr<float>(R_CFG);
    int32_t* pair = hptr<int32_t>(R_PAIR);
    int32_t* lane = hptr<int32_t>(R_LANE);
    int32_t* flags = hptr<int32_t>(R_FLAGS);
    uint32_t* seed = hptr<uint32_t>(R_SEED);
    int32_t* btab = hptr<int32_t>(R_BT);
    int32_t* used = hptr<int32_t>(R_USED);
    float* sigp = hptr<float>(R_SIGP);
    float* tstep = hptr<float>(R_TSTEP);
    int32_t* samp = hptr<int32_t>(R_SAMP);
    int32_t* stepi = hptr<int32_t>(R_STEPI);
    float* size = hptr<float>(R_SIZE);
    host_entry_.assign((size_t)(4 * S), 0);
    int64_t row = 0;
    cu[0] = 0;
    pass_.lanes.clear();
    pass_.marks.clear();
    for (int64_t i = 0; i < S; ++i) {
        const E& e = es[(size_t)i];
        const Job& j = *e.j;
        const Lane& ln = lanes_[(size_t)e.lane];
        const Cond& c = j.cond[e.branch];
        const int64_t N = j.tokens;
        if (joint()) {
            /* [conditioning | image]: the conditioning's rows from the plugin's copy at this lane
             * and branch, the image's from the compact order. */
            const int64_t P = c.lay.rows;
            const int64_t base = (2 * (int64_t)e.lane + e.branch) * store_rows_;
            for (int64_t k = 0; k < P; ++k) {
                src[row + k] = (int32_t)(base + k);
                pos[row + k] = (int32_t)k;
                tok[row + k] = 0;
            }
            for (int cc = 0; cc < 4; ++cc)
                std::memcpy(ropef + cc * n_tok + row, c.lay.rope_f.data() + cc * P, (size_t)P * 4);
            mcu[3 * i] = (int32_t)row;
            mcu[3 * i + 1] = (int32_t)(row + c.lay.text);
            row += P;
            const auto& reference = j.krea_reference;
            const int64_t R = reference.rows.size() / 64;
            /* The attention's target-to-reference bias covers [mcu[1], mcu[2]): the references
             * that take the fidelity boost, which is the last one. A two-picture edit's scene
             * comes first and takes none. */
            if (R > 0 && reference.boost_rows > 0 && reference.boost_rows < R)
                mcu[3 * i + 1] = (int32_t)(row + R - reference.boost_rows);
            if (R > 0) {
                uploads_.push_back({external_refs_, refs * 64 * 2, R * 64 * 2,
                                    reference.rows.data()});
                for (int64_t k = 0; k < R; ++k) {
                    src[row + k] = (int32_t)(-(1 + n_img + refs + k));
                    pos[row + k] = (int32_t)k;
                    tok[row + k] = 0;
                }
                for (int cc = 0; cc < 4; ++cc)
                    std::memcpy(ropef + cc * n_tok + row, reference.rope.data() + cc * R,
                                (size_t)R * sizeof(float));
                refs += R;
                row += R;
            }
            mcu[3 * i + 2] = (int32_t)row;
            for (int64_t k = 0; k < N; ++k) {
                src[row + k] = (int32_t)(-(1 + img + k));
                irows[img + k] = (int32_t)(row + k);
                pos[row + k] = (int32_t)k;
                tok[row + k] = 0;
            }
            for (int cc = 0; cc < 4; ++cc)
                std::memcpy(ropef + cc * n_tok + row, c.rope_img_f.data() + cc * N, (size_t)N * 4);
            img += N;
            icu[i + 1] = (int32_t)img;
        } else {
            for (int64_t k = 0; k < N; ++k) { pos[row + k] = (int32_t)k; tok[row + k] = 0; }
            for (int cc = 0; cc < 3; ++cc)
                std::memcpy(grope + cc * n_tok + row, c.rope_img.data() + cc * N, (size_t)N * 4);
        }
        row += N;
        cu[i + 1] = (int32_t)row;
        sig[i] = j.sigmas[(size_t)ln.step];
        sign[i] = j.sigmas[(size_t)ln.step + 1];
        sigp[i] = ln.step > 0 ? j.sigmas[(size_t)ln.step - 1] : 0.0f;
        tstep[i] = mode_of(j).discrete() ? j.tsteps[(size_t)ln.step] : 0.0f;
        const int boundary = j.req->sampler_switch_step;
        const bool finishing = boundary > 0 && ln.step >= boundary;
        samp[i] = finishing ? RAD_GEN_SAMPLER_DPMPP_2M : j.req->sampler;
        // Reset solver history at the handoff, but retain the latent, seed and sigma schedule.
        stepi[i] = finishing ? ln.step - boundary : ln.step;
        size[2 * i] = (float)j.req->height;
        size[2 * i + 1] = (float)j.req->width;
        host_entry_[(size_t)(4 * i)] = joint() ? (int32_t)c.lay.rows : 0;
        host_entry_[(size_t)(4 * i + 1)] = j.req->height;
        host_entry_[(size_t)(4 * i + 2)] = j.req->width;
        host_entry_[(size_t)(4 * i + 3)] = e.branch;
        const bool neg = e.branch == 1;
        cfg[i] = neg ? 0.0f : (j.n_branch > 1 ? j.req->cfg : 1.0f);
        pair[i] = neg ? -2 : (j.n_branch > 1 ? (int32_t)(i + 1) : -1);
        lane[i] = e.lane;
        int32_t f = 0;
        bool mark = false;
        if (!neg) {
            if (ln.step == 0 && (!j.req->advance || j.req->advance->input.empty()))
                f |= RAD_GEN_F_FIRST;
            if (j.req->inpaint) f |= RAD_GEN_F_INPAINT;
            if (ln.previews_done < (int32_t)ln.preview_at.size() &&
                ln.step + 1 == ln.preview_at[(size_t)ln.previews_done]) {
                f |= RAD_GEN_F_PREVIEW;
                mark = true;
            }
            if (j.req->experiment && j.req->experiment->detail && size_t(ln.step + 2) == j.sigmas.size())
                f |= RAD_GEN_F_PREVIEW;
            if (j.req->variations > 1 && ln.index == 0 && ln.step + 1 == j.split_step)
                f |= RAD_GEN_F_PREVIEW; // Capture x0 without requesting a VAE preview.
            if (j.stage < j.stages.size() && ln.step + 1 == j.stages[j.stage].from)
                f |= RAD_GEN_F_PREVIEW; // ... and at a stage boundary, for the resize.
            pass_.lanes.push_back(e.lane);
            pass_.marks.push_back(mark ? 1 : 0);
        }
        flags[i] = f;
        const uint64_t step_seed = j.req->advance && ln.step == 0
            ? j.req->advance->initial_seed : ln.seed;
        seed[2 * i] = uint32_t(step_seed);
        seed[2 * i + 1] = uint32_t(step_seed >> 32);
        if (joint()) continue;
        const std::vector<int32_t>& bt = kv_->block_table(c.seq, kv_group_);
        for (int64_t b = 0; b < pitch; ++b)
            btab[i * pitch + b] = b < (int64_t)bt.size() ? bt[(size_t)b] : -1;
        used[i] = (int32_t)c.lay.rows;
    }
    reg_[R_CU].used = (S + 1) * 4;
    reg_[R_POS].used = reg_[R_TOK].used = n_tok * 4;
    if (joint()) {
        mcu[3 * S] = (int32_t)n_tok;
        /* The mode-major order: every entry's text, then pictures, then image. */
        int32_t* mrows = hptr<int32_t>(R_MROWS);
        int32_t* msrc = hptr<int32_t>(R_MSRC);
        int32_t* mccu = hptr<int32_t>(R_MCCU);
        float* mrope = hptr<float>(R_MROPE);
        int64_t k = 0;
        for (int mode = 0; mode < 3; ++mode) {
            const int64_t k0 = k;
            int64_t nm = 0;
            for (int64_t i = 0; i < S; ++i) nm += mcu[3 * i + mode + 1] - mcu[3 * i + mode];
            for (int64_t i = 0; i < S; ++i) {
                mccu[mode * (S + 1) + i] = (int32_t)(k - k0);
                for (int32_t r = mcu[3 * i + mode]; r < mcu[3 * i + mode + 1]; ++r, ++k) {
                    mrows[k] = r;
                    msrc[k] = src[r];
                    for (int cc = 0; cc < 4; ++cc)
                        mrope[4 * k0 + cc * nm + (k - k0)] = ropef[cc * n_tok + r];
                }
            }
            mccu[mode * (S + 1) + S] = (int32_t)(k - k0);
            host_nmode_[mode] = k - k0;
        }
        reg_[R_MROWS].used = reg_[R_MSRC].used = n_tok * 4;
        reg_[R_MCCU].used = 3 * (S + 1) * 4;
        reg_[R_MROPE].used = 4 * n_tok * 4;
        reg_[R_SRC].used = n_tok * 4;
        reg_[R_IROWS].used = n_img * 4;
        reg_[R_ICU].used = (S + 1) * 4;
        reg_[R_MCU].used = (3 * S + 1) * 4;
        reg_[R_ROPEF].used = 4 * n_tok * 4;
    } else {
        reg_[R_GROPE].used = 3 * n_tok * 4;
    }
    reg_[R_SIG].used = reg_[R_SIGN].used = reg_[R_CFG].used = S * 4;
    reg_[R_SIGP].used = reg_[R_TSTEP].used = reg_[R_SAMP].used = reg_[R_STEPI].used = S * 4;
    reg_[R_SIZE].used = 2 * S * 4;
    reg_[R_PAIR].used = reg_[R_LANE].used = reg_[R_FLAGS].used = S * 4;
    reg_[R_SEED].used = 2 * S * 4;
    reg_[R_BT].used = joint() ? 0 : S * pitch * 4;
    reg_[R_USED].used = joint() ? 0 : S * 4;
    if (upload() < 0) return nullptr;
    finish_batches(n_tok, S, max_q, step);
    for (size_t rr = 0; rr < ranks_.size(); ++rr) {
        RadBatch& B = out_[rr];
        const int ri = (int)rr;
        B.max_ctx_len = max_ctx;
        B.gen = RAD_GEN_PASS_DENOISE;
        kout_[rr].block_table_pitch = pitch;
        kout_[rr].slot_mapping = nullptr;
        RadGenBatch& G = gout_[rr];
        G.rows = 0;
        G.n_seg = 0;
        G.seg_bidi_h = nullptr;
        G.n_px = 0;
        G.px_h = nullptr;
        G.inpaint = 0;
        G.n_lane = 0;
        G.lane_h = nullptr;
        G.rope = joint() ? nullptr : dptr<int32_t>(ri, R_GROPE);
        G.lane_dh = hptr<int32_t>(R_LANE);
        G.sigma_prev = dptr<float>(ri, R_SIGP);
        G.timestep = dptr<float>(ri, R_TSTEP);
        G.sampler = dptr<int32_t>(ri, R_SAMP);
        G.step = dptr<int32_t>(ri, R_STEPI);
        G.size_px = dptr<float>(ri, R_SIZE);
        G.entry_h = host_entry_.data();
        if (joint()) {
            G.src = dptr<int32_t>(ri, R_SRC);
            G.n_img = n_img;
            G.img_cu = dptr<int32_t>(ri, R_ICU);
            G.img_rows = dptr<int32_t>(ri, R_IROWS);
            G.mode_cu = dptr<int32_t>(ri, R_MCU);
            G.rope_f = dptr<float>(ri, R_ROPEF);
            G.slot_mapping = nullptr;
            G.mode_rows = dptr<int32_t>(ri, R_MROWS);
            G.mode_src = dptr<int32_t>(ri, R_MSRC);
            G.mode_ccu = dptr<int32_t>(ri, R_MCCU);
            G.n_mode_h = host_nmode_;
            G.mode_rope_f = dptr<float>(ri, R_MROPE);
        }
    }
    pass_.kind = RAD_GEN_PASS_DENOISE;
    for (const E& e : es) {
        if (e.branch) continue;
        Job& j = *job_locked(e.j->id);
        const Lane& ln = lanes_[(size_t)e.lane];
        if (j.req->variations > 1 && ln.index == 0 && ln.step + 1 == j.split_step)
            rb_.push_back({external_preview_, j.tokens * 64 * 2, j.branch_clean.data(),
                           int64_t(e.lane) * decl_.max_tokens * 64 * 2});
        if (auto& advance = j.req->advance) {
            const int64_t offset = int64_t(e.lane) * decl_.max_tokens * 64 * 2;
            const bool checkpoint = advance->direction == FlowDirection::Checkpoint;
            if (checkpoint || size_t(ln.step + 2) == j.sigmas.size())
                rb_.push_back({external_state_, j.tokens * 64 * 2, advance->output.data(), offset});
            if (!advance->input.empty() && (checkpoint || ln.step == 0))
                uploads_.push_back({external_state_, offset, j.tokens * 64 * 2, advance->input.data()});
            if (j.req->experiment && j.req->experiment->detail && size_t(ln.step + 2) == j.sigmas.size())
                rb_.push_back({external_preview_, j.tokens * 64 * 2,
                               j.req->experiment->detail->clean.data(), offset});
        }
        if (j.branch_upload) {
            uploads_.push_back({external_state_, int64_t(e.lane) * decl_.max_tokens * 64 * 2,
                               int64_t(j.branch_initial.size() * 2), j.branch_initial.data()});
            j.branch_upload = false;
        }
        if (j.stage_upload) {
            uploads_.push_back({external_state_, int64_t(e.lane) * decl_.max_tokens * 64 * 2,
                               int64_t(j.stage_initial.size() * 2), j.stage_initial.data()});
            j.stage_upload = false;
        }
        if (j.stage < j.stages.size() && ln.step + 1 == j.stages[j.stage].from) {
            j.stage_clean.resize(size_t(j.tokens * 64));
            rb_.push_back({external_preview_, j.tokens * 64 * 2, j.stage_clean.data(),
                           int64_t(e.lane) * decl_.max_tokens * 64 * 2});
        }
    }
    for (const E& e : es) {
        const Lane& ln = lanes_[(size_t)e.lane];
        if (!qwen_comfy() && !mode_of(*e.j).edit && !mode_of(*e.j).kroma) continue;
        if (e.branch || ln.step != 0 || e.j->req->advance) continue;
        const auto& initial = e.j->external_initial;
        uploads_.push_back({external_state_, int64_t(e.lane) * decl_.max_tokens * 64 * 2,
                            int64_t(initial.size() * 2), initial.data()});
    }
    return &out_[0];
}

const RadBatch* Driver::build_decode(int32_t l, bool preview, int step) {
    for (int g = 0; g < R_N; ++g) reg_[g].used = 0;
    const Lane& ln = lanes_[(size_t)l];
    const Job* j = job_locked(ln.job_id);
    if (!j) return nullptr;
    int32_t* cu = hptr<int32_t>(R_CU);
    cu[0] = 0;
    cu[1] = (int32_t)j->tokens;
    reg_[R_CU].used = 2 * 4;
    if (upload() < 0) return nullptr;
    finish_batches(j->tokens, 1, (int32_t)j->tokens, step);
    for (size_t rr = 0; rr < ranks_.size(); ++rr) {
        RadBatch& B = out_[rr];
        B.max_ctx_len = 0;
        B.gen = RAD_GEN_PASS_DECODE;
        B.n_kv_groups = 0;
        B.kv = nullptr;
        RadGenBatch& G = gout_[rr];
        G = RadGenBatch{};
        G.dec_lane = l;
        G.dec_height = j->req->height;
        G.dec_width = j->req->width;
        G.dec_preview = preview ? 1 : 0;
    }
    dec_bytes_ = (int64_t)j->req->width * j->req->height * decl_.pixel_channels;
    if (decodes_locally(*j))
        /* Whole tokens: an edit's canvas off the latent grid is decoded padded and cropped. */
        dec_bytes_ = int64_t(j->w_lat) * j->h_lat * decl_.latent_scale * decl_.latent_scale *
                     decl_.pixel_channels * local_decode_scale_ * local_decode_scale_;
    rb_.assign(1, Readback{ decl_.image_out, dec_bytes_, img_host_ });
    if (decodes_locally(*j)) {
        /* The plugin's picture, as read above. */
    } else if (mode_of(*j).kroma)
        rb_.assign(1, Readback{preview ? external_preview_ : external_state_, j->tokens * 64 * 2,
                               external_decoded_.data(), int64_t(l) * decl_.max_tokens * 64 * 2});
    else if (j->req->auxiliary)
        rb_.assign(1, Readback{external_decode_,j->tokens*decl_.latent_channels*2,external_decoded_.data()});
    if (j->req->experiment && j->req->experiment->detail) {
        const auto& pixels = j->req->advance->output;
        uploads_.push_back({external_state_, int64_t(l) * decl_.max_tokens * 64 * 2,
                            int64_t(pixels.size() * 2), pixels.data()});
    }
    pass_.kind = RAD_GEN_PASS_DECODE;
    pass_.job = j->id;
    pass_.lane = l;
    pass_.preview = preview;
    set_pass_mode(j->mode);
    return &out_[0];
}

int Driver::done() {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t now = rad_mono_ns();
    switch (pass_.kind) {
    case RAD_GEN_PASS_INITIALIZE: {
        Job* j = job_locked(pass_.job);
        if (!j) break;
        const auto& latent = j->req->advance->output;
        std::vector<float> field(latent.size());
        std::transform(latent.begin(), latent.end(), field.begin(), rad_bf16_to_f32);
        auto image = experiment_grid_image(j->w_lat, j->h_lat, field, {}, 1.0f);
        image.seed = j->req->seed;
        publish_image(*j, lanes_[size_t(pass_.lane)], std::move(image), false);
        break;
    }
    case RAD_GEN_PASS_COND: {
        Job* j = job_locked(pass_.job);
        if (!j) break;
        j->cond[pass_.branch].encoded = true;
        bool all = true;
        for (int b = 0; b < j->n_branch; ++b) all = all && j->cond[b].encoded;
        if (all) j->req->ticket->t_cond_ns = (int64_t)now;
        break;
    }
    case RAD_GEN_PASS_DENOISE:
        for (size_t i = 0; i < pass_.lanes.size(); ++i) {
            Lane& ln = lanes_[(size_t)pass_.lanes[i]];
            Job* j = job_locked(ln.job_id);
            if (!j) continue;
            if (ln.step == 0 && j->req->ticket->t_first_step_ns == 0)
                j->req->ticket->t_first_step_ns = (int64_t)now;
            ++j->req->ticket->denoiser_evaluations;
            ++ln.step;
            if (j->req->experiment && j->req->experiment->action == ExperimentAction::Reference)
                j->req->experiment->result.tensor_digests.push_back(tensor_digest(j->req->advance->output));
            const int32_t n_steps = (int32_t)j->sigmas.size() - 1;
            if (j->req->experiment && j->req->experiment->detail) {
                auto& detail = *j->req->experiment->detail;
                auto& advance = *j->req->advance;
                const auto nonfinite = [](uint16_t word) { return (word & 0x7f80u) == 0x7f80u; };
                if (std::any_of(advance.output.begin(), advance.output.end(), nonfinite) ||
                    (ln.step == n_steps && std::any_of(detail.clean.begin(), detail.clean.end(), nonfinite))) {
                    fail_locked(*j, RAD_E_STATE, "detail produced a nonfinite tensor");
                    continue;
                }
                const float sigma = j->sigmas[size_t(ln.step)];
                for (size_t i = 0; i < advance.output.size(); ++i) {
                    const uint8_t alpha = detail.alpha[(i / 64) * 4 + i % 4];
                    const float anchor = std::lerp(detail.anchor[i], detail.noise[i], sigma);
                    advance.input[i] = detail_blend(anchor, advance.output[i], alpha);
                    if (ln.step == n_steps)
                        advance.output[i] = alpha ? detail.clean[i] : rad_f32_to_bf16(detail.anchor[i]);
                }
            }
            if (j->stage < j->stages.size() && ln.step == j->stages[j->stage].from)
                enter_next_stage(*j, ln);
            if (pass_.marks[i]) ln.preview_due = true;
            if (ln.step >= n_steps) {
                j->req->ticket->t_denoised_ns = (int64_t)now;
                if (const auto& a = j->req->advance; a && a->direction != FlowDirection::Checkpoint) {
                    if (std::any_of(a->output.begin(), a->output.end(),
                                    [](uint16_t v) { return (v & 0x7f80u) == 0x7f80u; })) {
                        fail_locked(*j, RAD_E_STATE, "experimental flow produced a nonfinite tensor");
                        continue;
                    }
                    if (a->direction == FlowDirection::Invert) {
                        ln.finished = true;
                        ++j->images_done;
                        j->req->ticket->t_done_ns = (int64_t)now;
                        j->req->ticket->finish(RAD_OK);
                        continue;
                    }
                }
                ln.final_due = true;
            }
        }
        break;
    case RAD_GEN_PASS_DECODE: {
        Lane& ln = lanes_[(size_t)pass_.lane];
        Job* j = job_locked(pass_.job);
        if (!j) break;
        if (j->req->ticket->cancel.load()) break; // Do not start a remote decode for an abandoned pass.
        Image im;
        im.index = ln.index;
        im.w = j->req->width;
        im.h = j->req->height;
        im.ch = (int32_t)decl_.pixel_channels;
        im.seed = ln.seed;
        if (decodes_locally(*j)) {
            /* The plugin's RGB picture, handed on as the external decoders hand theirs: the same
             * path then brings a twice-sized preview to the requested size. */
            mm::FrameRGBA frame;
            const size_t W = size_t(j->req->width), H = size_t(j->req->height);
            const size_t PW = size_t(j->w_lat) * size_t(decl_.latent_scale);   /* the decoded, padded width */
            frame.w = int32_t(W) * local_decode_scale_;
            frame.h = int32_t(H) * local_decode_scale_;
            frame.rgba.resize(size_t(frame.w) * frame.h * 4);
            const uint8_t* src = static_cast<const uint8_t*>(img_host_);
            if (decl_.pixel_channels == 4) {
                for (size_t r = 0; r < H; ++r)
                    std::memcpy(&frame.rgba[r * W * 4], src + r * PW * 4, W * 4);
            } else if (local_decode_scale_ == 2) {
                /* The upscaling head's 12 bytes a pixel, dealt out: byte 4 o + 2 i + j of pixel
                 * (r, c) is colour o of pixel (2r + i, 2c + j). */
                for (size_t r = 0; r < H; ++r)
                    for (size_t c = 0; c < W; ++c) {
                        const uint8_t* px = src + (r * PW + c) * 12;
                        for (size_t k = 0; k < 4; ++k) {
                            uint8_t* out = &frame.rgba[((2 * r + k / 2) * 2 * W + 2 * c + k % 2) * 4];
                            out[0] = px[k]; out[1] = px[4 + k]; out[2] = px[8 + k]; out[3] = 255;
                        }
                    }
            } else {
                for (size_t r = 0; r < H; ++r)
                    for (size_t c = 0; c < W; ++c) {
                        const uint8_t* px = src + (r * PW + c) * 3;
                        uint8_t* out = &frame.rgba[(r * W + c) * 4];
                        out[0] = px[0]; out[1] = px[1]; out[2] = px[2]; out[3] = 255;
                    }
            }
            std::promise<mm::FrameRGBA> ready;
            ready.set_value(std::move(frame));
            ln.external_preview = pass_.preview;
            ln.external_decoding = ready.get_future().share();
            break;
        }
        if (j->req->auxiliary) {
            try {
                auto ticket = j->req->ticket;
                ln.external_preview = pass_.preview;
                const Mode& M = mode_of(*j);
                if (M.kroma) {
                    auto pipeline = M.kroma;
                    std::vector<uint16_t> rows(external_decoded_.begin(),
                                               external_decoded_.begin() + j->tokens * 64);
                    auto input = j->req->auxiliary;
                    ln.external_decoding = std::async(std::launch::async,
                        [pipeline,ticket,input,rows=std::move(rows)] {
                            return pipeline->decode(rows.data(),input->references.front(),ticket->cancel);
                        }).share();
                } else if (M.edit) {
                    auto pipeline = M.edit;
                    std::vector<uint16_t> rows(external_decoded_.begin(),
                                               external_decoded_.begin() + j->tokens * 64);
                    const krea::EditCanvas canvas{j->req->width, j->req->height};
                    ln.external_decoding = std::async(std::launch::async,
                        [pipeline,ticket,rows=std::move(rows),canvas] {
                            return pipeline->decode(rows.data(),canvas,ticket->cancel);
                        }).share();
                } else if (M.krea) {
                    auto pipeline = M.krea;
                    std::vector<uint16_t> rows(external_decoded_.begin(),
                                               external_decoded_.begin() + j->tokens * decl_.latent_channels);
                    const int32_t h = j->h_lat, w = j->w_lat;
                    ln.external_decoding = std::async(std::launch::async,
                        [pipeline,ticket,rows=std::move(rows),h,w] {
                            return pipeline->decode(rows.data(),h,w,ticket->cancel);
                        }).share();
                } else {
                    auto raw = qwen::vae_bchw_bf16(external_decoded_.data(),j->h_lat,j->w_lat);
                    auto pipeline = auxiliary_;
                    ln.external_decoding = std::async(std::launch::async,
                        [pipeline,ticket,raw=std::move(raw)] { return pipeline->decode(raw,ticket->cancel); }).share();
                }
            } catch (const std::exception& e) {
                fail_locked(*j,j->req->ticket->cancel.load() ? RAD_E_CANCELLED : RAD_E_IO,e.what());
            }
            break;
        } else im.px.assign((const uint8_t*)img_host_, (const uint8_t*)img_host_ + dec_bytes_);
        publish_image(*j,ln,std::move(im),pass_.preview);
        break;
    }
    default:
        break;
    }
    pass_ = Pass{};
    dec_bytes_ = 0;
    rb_.clear();
    uploads_.clear();
    return RAD_OK;
}

void Driver::publish_image(Job& j, Lane& ln, Image&& im, bool preview) {
    if (auto& experiment = j.req->experiment) {
        auto& state = *j.req->advance;
        auto& result = experiment->result;
        const bool initial = experiment->action == ExperimentAction::Initial;
        const bool refining = state.refinement_sigma > 0;
        result.step = initial ? 0 : refining ? state.step + 1 : ln.step;
        result.preview_kind = initial ? PreviewKind::InitialNoise
            : refining ? PreviewKind::RefinedImage
            : preview ? PreviewKind::CleanEstimate : PreviewKind::FinalImage;
        if (experiment->detail) {
            const auto& detail = *experiment->detail;
            const auto& s = detail.selection;
            constexpr int zoom = 2;
            const int x0 = (s.x - detail.grid.x * 8 * detail.display_scale) * zoom;
            const int y0 = (s.y - detail.grid.y * 8 * detail.display_scale) * zoom;
            const int w = s.width * zoom, h = s.height * zoom;
            if (im.ch != 4 || im.w != j.req->width * detail.display_scale ||
                im.h != j.req->height * detail.display_scale || x0 < 0 || y0 < 0 ||
                x0 + w > im.w || y0 + h > im.h) {
                fail_locked(j, RAD_E_STATE, "the detail decoder did not return the source display scale");
                return;
            }
            mm::FrameRGBA sampled{w, h, std::vector<uint8_t>(size_t(w) * h * 4)};
            for (int row = 0; row < h; ++row)
                std::memcpy(sampled.rgba.data() + size_t(row) * w * 4,
                            im.px.data() + (size_t(y0 + row) * im.w + x0) * 4, size_t(w) * 4);
            mm::FrameRGBA display;
            mm::resize_lanczos_rgba(sampled, s.width, s.height, &display);
            auto& tile = result.detail_tile;
            tile.w = display.w;
            tile.h = display.h;
            tile.ch = 4;
            tile.seed = detail.seed;
            tile.px = std::move(display.rgba);
            result.step = detail.target;
            result.steps = detail.target;
            result.denoiser_evaluations = j.req->ticket->denoiser_evaluations.load();
            result.preview_kind = PreviewKind::RefinedImage;
            result.tensor_digest = tensor_digest(detail.clean);
            result.checkpoint = encode_detail(detail, state);
        } else if (experiment->action != ExperimentAction::Reference) {
            result.tensor_digest = tensor_digest(state.output);
            result.checkpoint = encode_checkpoint({result.step, state.initial_seed, std::move(state.output)},
                                                  state.signature);
        }
        if (!experiment->detail) result.preview = std::move(im);
        if (!experiment->checkpoint_stage_path.empty()) {
            const uint64_t start = rad_mono_ns();
            std::string error;
            if (!write_experiment_checkpoint(experiment->checkpoint_stage_path, result.checkpoint, error)) {
                fail_locked(j, RAD_E_IO, error);
                return;
            }
            result.checkpoint.clear();
            result.checkpoint_write_ms = double(rad_mono_ns() - start) / 1e6;
        }
        const uint64_t end = rad_mono_ns();
        result.lane_ms = double(end - j.lane_start_ns) / 1e6;
        ln.finished = true;
        ++j.images_done;
        j.req->ticket->t_done_ns = int64_t(end);
        j.req->ticket->finish(RAD_OK);
        return;
    }
    if (preview) {
        im.preview = true;
        im.preview_no = ln.previews_done++;
        ln.preview_due = false;
    } else {
        ln.final_due = false;
        ln.finished = true;
        ++j.images_done;
    }
    j.req->ticket->push(std::move(im));
    if (!preview && j.images_done < j.req->variations && j.req->variations > 1) {
        // Reuse conditioning, references and the same physical lane. Only the suffix is rerun.
        try {
            const uint64_t seed = j.req->seed + uint64_t(j.images_done);
            std::vector<uint16_t> noise;
            if (mode_of(j).kroma) {
                provider::Tensor zero;
                const uint64_t h = j.req->height / 8, w = j.req->width / 8;
                zero.dtype = "F32"; zero.shape = {1, 16, h, w}; zero.data.resize(size_t(16 * h * w * 4));
                noise = kroma_enhance::initial_rows(zero, j.req->height, j.req->width, seed, 1.0f);
            } else if (qwen_comfy()) {
                const auto normal = qwen::torch_cpu_noise(seed, j.h_lat, j.w_lat);
                noise.resize(normal.size());
                for (size_t i = 0; i < normal.size(); ++i) noise[i] = rad_f32_to_bf16(normal[i]);
            } else {
                noise = krea::edit_noise(seed, {j.req->width, j.req->height});
            }
            if (noise.size() != j.branch_clean.size()) throw std::runtime_error("branch latent geometry mismatch");
            const float sigma = j.sigmas[size_t(j.split_step)];
            j.branch_initial.resize(noise.size());
            for (size_t i = 0; i < noise.size(); ++i)
                j.branch_initial[i] = rad_f32_to_bf16((1.0f - sigma) * rad_bf16_to_f32(j.branch_clean[i]) +
                                                     sigma * rad_bf16_to_f32(noise[i]));
            j.branch_upload = true;
            ln.index = j.images_done; ln.seed = seed; ln.step = j.split_step;
            ln.finished = false; ln.previews_done = 0;
            ln.preview_at.erase(std::remove_if(ln.preview_at.begin(), ln.preview_at.end(),
                [&](int at) { return at <= j.split_step; }), ln.preview_at.end());
        } catch (const std::exception& e) { fail_locked(j, RAD_E_IO, e.what()); }
    }
    if (j.images_done >= j.req->n * j.req->variations) {
        j.req->ticket->t_done_ns = int64_t(rad_mono_ns());
        j.req->ticket->finish(RAD_OK);
    }
}

void Driver::poll_external_decodes() {
    for (auto& ln : lanes_) {
        if (!ln.external_decoding.valid() ||
            ln.external_decoding.wait_for(std::chrono::seconds(0)) != std::future_status::ready) continue;
        Job* j = job_locked(ln.job_id);
        try {
            const auto& pixels = ln.external_decoding.get();
            if (j && !j->failed && !j->req->ticket->cancel.load()) {
                Image im;
                im.index = ln.index; im.ch = 4; im.seed = ln.seed;
                /* A decoder with 2x upscaling built in hands back twice the requested size. A
                 * finished picture keeps it, including a finished experiment. A preview or a
                 * repaint (whose kept pixels are at the requested size) uses the requested size. */
                const bool twice = pixels.w == 2 * j->req->width && pixels.h == 2 * j->req->height;
                if (twice && (ln.external_preview || j->req->inpaint)) {
                    mm::FrameRGBA sized;
                    mm::resize_lanczos_rgba(pixels, j->req->width, j->req->height, &sized);
                    im.w = sized.w; im.h = sized.h; im.px = std::move(sized.rgba);
                } else {
                    im.w = pixels.w; im.h = pixels.h; im.px = pixels.rgba;
                }
                publish_image(*j,ln,std::move(im),ln.external_preview);
            }
        } catch (const std::exception& e) {
            if (j) fail_locked(*j,j->req->ticket->cancel.load() ? RAD_E_CANCELLED : RAD_E_IO,e.what());
        }
        ln.external_decoding = {};
    }
}

}  /* namespace gen */
}  /* namespace rad */
