/* engine_gen_arena.cpp -- Stage 6b: an image generator's arena committed per request
 * (docs/MEMORY_PRESSURE.md, "Implementation notes -- Stage 6b").
 *
 * Stage 6 made the arena elastic: its transient region and scratch go back to the card while the
 * engine is idle, and come back whole before the next pass. Whole is the plan for the largest
 * image (--image-gen-max-pixels): krea2's 6.84 GiB of transients at 2048 x 2048, though a 768 x 768
 * render's passes carry a fifth of the rows. Here the arena gets levels by pixel bucket, as a text
 * engine's has by step size: the plugin declares again at the bucket's rows
 * (RadBuildCtx::shape_probe), and plan_level packs the same buffers, with the fixed region where
 * it was, into [fixed, end). A request runs at the smallest level holding its largest pass; only
 * that level's transients and the scratch tail are committed.
 *
 * Why it is safe:
 *   - A level's buffers have the real declare's ops and kernels, only fewer rows, and every
 *     transient is written before it is read inside a pass, so a level switch between passes
 *     loses nothing and its new offsets hold no stale data that matters.
 *   - The driver never builds a pass larger than the active level (set_rows_cap), and Ctx's
 *     operand guard refuses one that is anyway, so no kernel reaches an uncommitted page.
 *   - A switch happens only on the loop thread between passes, with every stream drained.
 *   - Growing commits under a claim (mem_arena_short_, restored with the parked regions in
 *     mem_weights_tick); shrinking only decommits, which needs none. */
#include "engine_priv.h"
#include "gen/pass.h"

#include <algorithm>
#include <cmath>

namespace rad {

/* The 1 MiB above a level's last buffer: a kernel writing past its rows lands in committed memory
 * the level does not use rather than an unbacked page (the text levels' guard). */
static constexpr int64_t kGenLevelGuard = 1ll << 20;

bool Engine::gen_levels_wanted() const {
    if (cfg_.mem_arena_gen_levels != "on" || cfg_.mem_arena_park != "on" || cfg_.mem_manager == "off" ||
        cfg_.mem_vram_decommit == "off" || ranks_.size() != 1)
        return false;
    const Program& p = ranks_[0]->program;
    return p.is_generator() &&
           (p.generator.layout == RAD_GEN_LAYOUT_JOINT_STEP || p.generator.layout == RAD_GEN_LAYOUT_JOINT_GRID);
}

/* The rows of each bucket's largest pass, for every mode the program serves: a denoising step of
 * one image, its conditioning at the declared bound, an edit's picture at the target's grid, and
 * both branches when guidance is on by default. Levels within 3% of a larger one are dropped, and
 * any at the full step size (the full plan is level 0). */
std::vector<int64_t> Engine::gen_bucket_rows() const {
    std::vector<int64_t> px, rows;
    if (parse_pixel_buckets(cfg_.mem_arena_gen_buckets, &px) < 0) return rows;
    const Program& p = ranks_[0]->program;
    std::vector<const RadGeneratorDecl*> modes;
    for (const RadGeneratorDecl& d : p.gen_modes) modes.push_back(&d);
    if (modes.empty()) modes.push_back(&p.generator);
    for (const RadGeneratorDecl* d : modes) {
        const int64_t ls = std::max<int64_t>(d->latent_scale, 1);
        const bool guided = d->cfg_original ? d->default_cfg > 0.0 : d->default_cfg > 1.0;
        const int64_t branches = guided ? 2 : 1;
        const int64_t cond = std::min<int64_t>(d->cond_rows, cfg_.max_tok);
        for (int64_t P : px) {
            const int64_t side = (int64_t)std::ceil(std::sqrt((double)P));
            const int64_t g = (side + ls - 1) / ls, t = g * g;
            if (d->layout == RAD_GEN_LAYOUT_JOINT_GRID) {
                /* A cached prefix: a denoising entry is the image's tokens, the conditioning its
                 * own pass (one branch at a time); references ride in the conditioning. */
                rows.push_back(std::max(branches * t, cond));
                continue;
            }
            rows.push_back(branches * (t + cond));
            if (d->max_refs > 0) rows.push_back(branches * (2 * t + cond));
        }
    }
    std::sort(rows.begin(), rows.end());
    std::vector<int64_t> out;
    for (size_t i = 0; i < rows.size(); ++i) {
        const int64_t R = rows[i];
        if (R < 256 || R >= cfg_.max_tok) continue;
        if (i + 1 < rows.size() && rows[i + 1] < cfg_.max_tok && rows[i + 1] * 100 <= R * 103) continue;
        if (!out.empty() && out.back() == R) continue;
        out.push_back(R);
    }
    return out;
}

void Engine::gen_levels_bind() {
    gen_levels_ = false;
    gen_level_rows_.clear();
    gen_level_end_.clear();
    gen_level_ = 0;
    mem_arena_short_ = 0;
    if (!gen_levels_wanted()) return;
    Rank& r = *ranks_[0];
    if (!mem_arena_elastic_ || !r.ctx.arena().elastic()) {
        RAD_INFO("image arena levels: off -- the arena is not elastic (--mem-arena-park)");
        return;
    }
    if (r.arena_levels.empty()) {
        RAD_INFO("image arena levels: off -- the '%s' plugin gave no smaller level (see the sizing "
                 "declare's lines above)", plugins_.arch_plugin.c_str());
        return;
    }
    gen_level_rows_.push_back(cfg_.max_tok);
    gen_level_end_.push_back(r.program.arena_bytes);
    for (const ArenaLevel& lv : r.arena_levels) {
        const int k = r.ctx.add_level(lv.rows, lv.offset, lv.decl);
        if (k != (int)gen_level_rows_.size()) {
            RAD_WARN("image arena levels: the level for %lld rows would not bind; the arena is "
                     "committed whole", (long long)lv.rows);
            gen_level_rows_.clear();
            gen_level_end_.clear();
            (void)r.ctx.set_level(0);
            if (r.ctx.arena().initial_hole() > 0) (void)r.ctx.arena().commit_range(0, r.ctx.arena().bytes());
            return;
        }
        gen_level_rows_.push_back(lv.rows);
        gen_level_end_.push_back(lv.end);
    }
    gen_levels_ = true;
    /* Started at the smallest level (the arena left the rest uncommitted): switch to it now. */
    if (r.ctx.arena().initial_hole() > 0) {
        size_t k0 = 1;
        for (size_t k = 1; k < gen_level_rows_.size(); ++k)
            if (gen_level_rows_[k] < gen_level_rows_[k0]) k0 = k;
        if (gen_level_apply((int)k0, "the start") != RAD_OK) {
            RAD_WARN("image arena levels: the start's level did not apply; the arena is committed whole");
            Arena& A = r.ctx.arena();
            (void)A.commit_range(0, A.bytes());
            (void)r.ctx.set_level(0);
        }
    }
    std::string s;
    for (size_t k = 1; k < gen_level_rows_.size(); ++k)
        s += fmt("%s%lld rows: %s", k > 1 ? ", " : "", (long long)gen_level_rows_[k],
                 humanb(gen_level_end_[k] - r.program.arena_fixed_bytes).c_str());
    RAD_INFO("image arena levels: a request commits its level's transients (%s; all %s at the full "
             "plan) above %s of fixed buffers, plus %s of scratch", s.c_str(),
             humanb(r.program.arena_bytes - r.program.arena_fixed_bytes).c_str(),
             humanb(r.program.arena_fixed_bytes).c_str(),
             humanb(r.ctx.arena().bytes() - r.ctx.arena().scratch_offset()).c_str());
}

int64_t Engine::gen_start_hole_from() const {
    if (!gen_levels_wanted()) return -1;
    if (!VMem::supported() || ranks_.empty() || ranks_[0]->arena_levels.empty()) {
        RAD_INFO("image arena: starts whole (%s)", !VMem::supported() ? "no VMem" : "no smaller level");
        return -1;
    }
    const ArenaLevel* sm = nullptr;
    for (const ArenaLevel& lv : ranks_[0]->arena_levels)
        if (!sm || lv.rows < sm->rows) sm = &lv;
    return sm->end + kGenLevelGuard;
}

/* A lower bound of what Arena::init leaves out (its hole runs to the scratch tail, which starts at
 * or past the plan's end): the startup claim never asks less than the start commits. */
int64_t Engine::gen_start_hole_estimate() const {
    const int64_t lo = gen_start_hole_from();
    if (lo < 0) return 0;
    const int64_t g = Arena::granule();
    const int64_t hi = ranks_[0]->program.arena_bytes / g * g;
    const int64_t lo_al = (lo + g - 1) / g * g;
    return std::max<int64_t>(0, hi - lo_al);
}

int Engine::gen_level_for(int64_t rows) const {
    int level = 0;
    for (size_t k = 1; k < gen_level_rows_.size(); ++k)
        if (gen_level_rows_[k] >= rows && (level == 0 || gen_level_rows_[k] < gen_level_rows_[(size_t)level]))
            level = (int)k;
    return level;
}

/* The ranges `level` needs committed: its transients (from the fixed region's end to the level's
 * end and the guard, rounded out to the granule as a commit rounds) and the scratch tail. */
static void level_ranges(const Arena& A, int64_t fixed, int64_t end, int64_t out[2][2]) {
    const int64_t g = Arena::granule();
    const int64_t scr = A.scratch_offset();
    const int64_t lo = fixed / g * g;
    const int64_t hi = std::min<int64_t>(scr, (end + kGenLevelGuard + g - 1) / g * g);
    out[0][0] = lo; out[0][1] = std::max<int64_t>(0, hi - lo);
    out[1][0] = scr / g * g; out[1][1] = A.bytes() - out[1][0];
}

int64_t Engine::gen_level_shortfall(int level) const {
    if (!gen_levels_ || level < 0 || level >= (int)gen_level_end_.size()) return 0;
    const Rank& r = *ranks_[0];
    const Arena& A = r.ctx.arena();
    int64_t rg[2][2];
    level_ranges(A, r.program.arena_fixed_bytes, gen_level_end_[(size_t)level], rg);
    return A.uncommitted_in(rg[0][0], rg[0][1]) + A.uncommitted_in(rg[1][0], rg[1][1]);
}

int Engine::gen_level_apply(int level, const char* why) {
    if (!gen_levels_ || level < 0 || level >= (int)gen_level_end_.size()) return RAD_E_INVAL;
    Rank& r = *ranks_[0];
    Arena& A = r.ctx.arena();
    int64_t rg[2][2];
    level_ranges(A, r.program.arena_fixed_bytes, gen_level_end_[(size_t)level], rg);
    const int64_t before = A.committed();
    for (const auto& x : rg)
        if (const int rc = A.commit_range(x[0], x[1]); rc < 0) {
            RAD_WARN("image arena: committing the level for %lld rows failed: %s",
                     (long long)gen_level_rows_[(size_t)level], rad_strerror(rc));
            return rc;
        }
    /* Every buffer of the level is backed now: switch, then give back what lies above it. */
    if (const int rc = r.ctx.set_level(level); rc < 0) return rc;
    const int64_t top = rg[0][0] + rg[0][1];
    const int64_t freed = top < rg[1][0] ? A.decommit_range(top, rg[1][0] - top) : 0;
    if (level != gen_level_) ++gen_level_switches_;
    if (A.committed() > before) ++gen_level_grows_;
    gen_level_ = level;
    mem_arena_short_ = 0;
    if (gen_) gen_->set_rows_cap(gen_level_rows_[(size_t)level]);
    RAD_INFO("image arena: level %d for passes of %lld rows for %s: %s committed of %s (%s%s)",
             level, (long long)gen_level_rows_[(size_t)level], why ? why : "a request",
             humanb(A.committed()).c_str(), humanb(A.bytes()).c_str(),
             A.committed() >= before ? "+" : "-",
             humanb(A.committed() >= before ? A.committed() - before : freed).c_str());
    return RAD_OK;
}

/* Before each pass (loop thread, nothing in flight): the level the live requests need. A smaller
 * one, or one already backed, is taken at once; a larger one waits for a claim, as a parked arena
 * does (mem_arena_short_; the driver builds no pass past the cap meanwhile). Nothing changes while
 * the arena is parked (the restore picks the level) or while no request is live (an idle arena
 * stays as it is until a park order takes it). */
void Engine::gen_level_tick() {
    if (!gen_levels_ || !gen_ || mem_arena_parked_) return;
    const int64_t need = gen_->rows_needed();
    if (need <= 0) {
        mem_arena_short_ = 0;   /* the request that wanted more is gone */
        return;
    }
    const int level = gen_level_for(need);
    if (level == gen_level_ && mem_arena_short_ == 0) return;
    const int64_t short_bytes = gen_level_shortfall(level);
    if (short_bytes == 0) {
        (void)gen_level_apply(level, level == gen_level_ ? "a request" : "the next request");
        return;
    }
    /* A larger level: claimed and committed by mem_weights_tick. */
    gen_level_want_ = level;
    mem_arena_short_ = short_bytes;
    gen_->set_rows_cap(gen_level_rows_[(size_t)gen_level_]);
}

}  /* namespace rad */
