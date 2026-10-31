/* engine_draft.cpp -- the two drafter drivers (spec §10).
 *
 * A draft head runs as extra passes after the trunk step. SERIAL runs `depth` dependent passes;
 * BLOCK runs a context pass, then one pass that fills the whole block. The architecture plugin
 * declares which (rad_declare_drafter); nothing here depends on the model.
 */
#include "engine_priv.h"
#include "build/rad_build.h"

#include "sample/mtp_couple_evidence.h"
#include "sched/mtp_couple_bind.h"
#include "sched/mtp_couple_plan.h"
#include "sched/scheduler.h"
#include "sched/forest_proposal.h"
#include "device/device.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace rad {

/* ------------------------------------------------------------------ the card's step state */
/* Every rank's zeroed StepSlots and sorted end-of-generation ids, and the pinned host copy of rank
 * 0's slots the step reads back. Allocated once at start, so the step path never allocates. */
int Engine::step_state_init() {
    std::vector<int32_t> eog;
    if (vocab_) eog = vocab_->eog();
    std::sort(eog.begin(), eog.end());
    eog.erase(std::unique(eog.begin(), eog.end()), eog.end());
    const int64_t n_slot = cfg_.max_seqs > 0 ? cfg_.max_seqs : 1;
    const int64_t slot_bytes = n_slot * (int64_t)sizeof(StepSlot);
    for (auto& rk : ranks_) {
        RAD_TRY(rad_dev_set(rk->device));
        rk->step_slots = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_DEVICE));
        rk->n_eog = (int32_t)eog.size();
        rk->eog = static_cast<int32_t*>(
            rad_dev_alloc(std::max<int64_t>(1, (int64_t)eog.size()) * 4, RAD_MEM_DEVICE));
        if (!rk->step_slots || !rk->eog) {
            RAD_ERR("step state: no device memory for %lld slot(s) on card %d",
                    (long long)n_slot, rk->device);
            return RAD_E_NOMEM;
        }
        RAD_TRY(rad_memset_async(rk->step_slots, 0, slot_bytes, rk->ctx.stream()));
        if (!eog.empty())
            RAD_TRY(rad_memcpy_async(rk->eog, eog.data(), (int64_t)eog.size() * 4,
                                     rk->ctx.stream()));
        RAD_TRY(rad_stream_sync(rk->ctx.stream()));
    }
    if (!ranks_.empty()) RAD_TRY(rad_dev_set(ranks_[0]->device));
    slots_host_ = static_cast<StepSlot*>(rad_dev_alloc(slot_bytes, RAD_MEM_HOST_PINNED));
    if (!slots_host_) return RAD_E_NOMEM;
    if (cfg_.dflash_mode == "forest") {
        forest_readback_=static_cast<int32_t*>(rad_dev_alloc(9*4,RAD_MEM_HOST_PINNED));
        if (!forest_readback_) return RAD_E_NOMEM;
        RAD_INFO("Adaptive forest experimental gate: single decode; constrained, short-budget "
                 "and batched requests use native chain; transitions serialized");
    }

    /* --draft-coupling: the head's two planes, found by name in the declared program, and the
     * pinned staging beside them. A program without them is refused rather than served
     * uncoupled. */
    mtp_couple_ = cfg_.draft_coupling;
    dflash_couple_ = !ranks_.empty() && ranks_[0]->sampler.dflash_coupling();
    if (dflash_couple_) {
        if (mtp_couple_ || drafter_.kind != RAD_DRAFT_BLOCK || drafter_.depth < 1 ||
            drafter_.depth > RAD_MTP_COUPLE_MAX_ROUNDS || ranks_.size() != 1)
            return RAD_E_UNSUPPORTED;
        const Program& prog = ranks_[0]->program;
        for (size_t i = 1; i < prog.buffers.size(); ++i) {
            const auto& name = prog.buffers[i].name;
            if (name.size() >= 15 && name.compare(name.size() - 15, 15, "df_couple_draws") == 0)
                dflash_draws_buf_ = (rad_buf)i;
            if (name.size() >= 15 && name.compare(name.size() - 15, 15, "df_couple_state") == 0)
                dflash_state_buf_ = (rad_buf)i;
        }
        if (!dflash_draws_buf_ || !dflash_state_buf_) return RAD_E_STATE;
        const auto& sd = prog.buffers[dflash_state_buf_].decl;
        if (sd.rank != 3 || sd.shape[0] != drafter_.depth ||
            sd.shape[2] != RAD_DFLASH_COUPLE_STATE_WORDS) return RAD_E_SHAPE;
        dflash_couple_rows_ = sd.shape[1];
        dflash_draw_stage_ = (RadDflashCoupleDraw*)rad_dev_alloc(
            n_slot * sizeof(RadDflashCoupleDraw), RAD_MEM_HOST_PINNED);
        dflash_readback_ = (RadDflashCoupleState*)rad_dev_alloc(
            drafter_.depth * dflash_couple_rows_ * sizeof(RadDflashCoupleState), RAD_MEM_HOST_PINNED);
        if (!dflash_draw_stage_ || !dflash_readback_) return RAD_E_NOMEM;
        RAD_INFO("DFlash2 coupled LIVE: conditional top-16 proposals and maximal target coupling");
    }
    if (mtp_couple_) {
        /* The explicit --draft-coupling option belongs to the serial MTP
         * protocol. DFlash2 has its own automatically declared block protocol. */
        if (drafter_.kind != RAD_DRAFT_SERIAL || drafter_.depth <= 0) {
            RAD_ERR("--draft-coupling on requires the linear serial draft chain (RAD_DRAFT_SERIAL "
                    "with depth > 0); this model declares drafter '%s' kind %d depth %d, which has "
                    "no per-round draw to couple",
                    drafter_.name ? drafter_.name : "(none)", drafter_.kind, drafter_.depth);
            return RAD_E_UNSUPPORTED;
        }
        const Program& prog = ranks_[0]->program;
        for (size_t i = 0; i < prog.buffers.size(); ++i) {
            const std::string& name = prog.buffers[i].name;
            auto ends = [&](const char* suffix) {
                const size_t n = std::strlen(suffix);
                return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
            };
            if (ends("mtp_couple_draws")) couple_draws_buf_ = (rad_buf)i;
            if (ends("mtp_couple_state")) couple_state_buf_ = (rad_buf)i;
        }
        if (!couple_draws_buf_ || !couple_state_buf_) {
            RAD_ERR("--draft-coupling on, but the architecture declared no coupled MTP planes; "
                    "this model's drafter cannot couple");
            return RAD_E_STATE;
        }
        const RadBufDecl& sd = prog.buffers[couple_state_buf_].decl;
        if (sd.rank != 3 || sd.shape[2] != (int64_t)RAD_MTP_COUPLE_STATE_WORDS) {
            RAD_ERR("--draft-coupling: 'mtp_couple_state' is not the [rounds, rows, %d]-word "
                    "plane the coupling reads", (int)RAD_MTP_COUPLE_STATE_WORDS);
            return RAD_E_STATE;
        }
        couple_rows_ = sd.shape[1];
        /* One entry per card slot, indexed by StepEntry::card as slots_host_ is. */
        couple_by_card_.assign((size_t)n_slot, RadMtpCoupleDraw{});
        couple_draw_stage_ = static_cast<RadMtpCoupleDraw*>(
            rad_dev_alloc(n_slot * (int64_t)sizeof(RadMtpCoupleDraw), RAD_MEM_HOST_PINNED));
        couple_readback_ = static_cast<RadMtpCoupleState*>(rad_dev_alloc(
            (int64_t)drafter_.depth * couple_rows_ * (int64_t)sizeof(RadMtpCoupleState),
            RAD_MEM_HOST_PINNED));
        if (!couple_draw_stage_ || !couple_readback_) return RAD_E_NOMEM;
        RAD_INFO("MTP coupled LIVE: %d linear round(s), x~Q from the final reranked top8, maximal "
                 "coupling at the verify; fixed-seed tokens are NOT preserved", drafter_.depth);
    }

    RAD_TRY(rad_event_create_as(&step_end_, RAD_EVENT_LOCAL | RAD_EVENT_HOST_WAIT));
    return RAD_OK;
}

void Engine::step_state_fini() {
    for (auto& rk : ranks_) {
        (void)rad_dev_set(rk->device);
        if (rk->step_slots) rad_dev_free(rk->step_slots, RAD_MEM_DEVICE);
        if (rk->eog) rad_dev_free(rk->eog, RAD_MEM_DEVICE);
        rk->step_slots = nullptr;
        rk->eog = nullptr;
    }
    if (forest_readback_) rad_dev_free(forest_readback_,RAD_MEM_HOST_PINNED);
    forest_readback_=nullptr;
    if (slots_host_) rad_dev_free(slots_host_, RAD_MEM_HOST_PINNED);
    slots_host_ = nullptr;
    if (couple_draw_stage_) rad_dev_free(couple_draw_stage_, RAD_MEM_HOST_PINNED);
    if (couple_readback_) rad_dev_free(couple_readback_, RAD_MEM_HOST_PINNED);
    couple_draw_stage_ = nullptr;
    couple_readback_ = nullptr;
    if (dflash_draw_stage_) rad_dev_free(dflash_draw_stage_, RAD_MEM_HOST_PINNED);
    if (dflash_readback_) rad_dev_free(dflash_readback_, RAD_MEM_HOST_PINNED);
    dflash_draw_stage_ = nullptr;
    dflash_readback_ = nullptr;
    if (step_end_) rad_event_destroy(step_end_);
    step_end_ = nullptr;
}

/* ------------------------------------------------------------------ the serial driver
 *
 * RAD_DRAFT_SERIAL: one head pass per drafted token after the trunk step (MTP, EAGLE, Medusa).
 * Round 1 consumes the sampled token and the hidden state of the position it came from, which
 * depends on how many drafts were accepted; it runs in the history pass, whose rows include that
 * position (RadBatch::draft_out_ids).
 *
 * The card, not the host, resolves those positions (sched/advance.h): behind the trunk's sampler
 * every rank runs the acceptance into its StepSlots, and an advance before each draft pass fills
 * in its positions and tokens. So the host issues the whole step (trunk, history, every round)
 * without waiting and reads back once after the last round, instead of idling the card for a
 * readback, commit and batch build per step.
 *
 * Each pass is an ordinary RadBatch through the same barrier and sampler chain; `draft_pass`
 * tells the plugin to run the head. Tokens go out through set_draft(), like prompt lookup's; a
 * sequence the head declined keeps n_draft 0, leaving it to the n-gram drafter.
 */
bool Engine::serial_drafting() const {
    return drafter_.kind == RAD_DRAFT_SERIAL && drafter_.depth > 0;
}

/* One advance on every rank against the scheduler's latest build, over its first `rows` rows
 * when given, else all. */
int Engine::advance_all(int mode, int round, bool from_proposal, int rows) {
    for (size_t i = 0; i < ranks_.size(); ++i) {
        Rank& rk = *ranks_[i];
        AdvanceArgs a = sched_.advance_args((int)i);
        if (rows >= 0 && rows < a.n_seq) a.n_seq = rows;
        a.mode  = mode;
        a.round = round;
        a.st    = rk.step_slots;
        a.eog   = rk.eog;
        a.n_eog = rk.n_eog;
        if (mode == ADV_ACCEPT && sched_.plan().spec_is_tree)
            a.verified_accept = static_cast<const int32_t*>(rk.ctx.buf_ptr(rk.forest_accept));
        else if (mode == ADV_ACCEPT && rk.sampler.block_accept_buffer())
            a.verified_accept = static_cast<const int32_t*>(rk.ctx.buf_ptr(rk.sampler.block_accept_buffer()));
        if (from_proposal) {
            a.src = static_cast<const int32_t*>(drafter_.proposal ? rk.ctx.buf_ptr(drafter_.proposal)
                                                                  : rk.ctx.buf_ptr(rk.tok_buf));
            a.src_pitch = (drafter_.proposal && drafter_.proposal_pitch > 0)
                              ? drafter_.proposal_pitch : 1;
        } else {
            a.src = static_cast<const int32_t*>(rk.ctx.buf_ptr(rk.tok_buf));
        }
        if (!a.src || !a.st) {
            RAD_ERR("drafter '%s': rank %zu has no %s to advance from", drafter_.name, i,
                    a.st ? "proposal buffer" : "step state");
            return RAD_E_STATE;
        }
        RAD_TRY(step_advance(a, rk.ctx.stream()));
    }
    return RAD_OK;
}

/* Issue the step's draft passes behind it, without waiting. After the trunk's ranks join: the
 * acceptance on every rank, the sampled-id readback (before a round can overwrite them), the
 * history pass and every round, then the final proposal into the slots and their readback.
 * Nothing synchronises here; collect_step has the step's one wait. */
int Engine::issue_serial_drafter(int step, StepOut& so) {
    serial_rounds_ = 0;
    serial_rows_   = 0;
    serial_done_   = 0;
    /* A step issued ahead continues from the card's acceptance, so run it even without drafts. */
    if (!serial_drafting()) {
        if (pipelining_) RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
        return RAD_OK;
    }

    RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    RAD_TRY(collect_issue(so));

    int rounds = drafter_.depth;
    serial_row_.resize((size_t)cfg_.max_seqs);
    /* `n` counts rows that can draft. It can be zero while the history pass still has work (a
     * mid-prompt sequence has hidden states the head needs but no token to propose from). */
    const int n = sched_.serial_begin(&rounds, serial_row_.data(), (int)serial_row_.size());
    if (rounds <= 0) return RAD_OK;
    serial_rounds_ = rounds;
    serial_rows_   = n;
    /* Before any serial pass reads a draw; round 1 is the history pass below. */
    if (mtp_couple_ && n > 0) RAD_TRY(stage_couple_draws(n));

    /* RADIANCE_DEBUG_STAGE: running means of a draft pass's host time: batch + advance, greedy
     * sampler chain, barrier release and issue. They cost the step nothing until their sum exceeds
     * the previous pass's device time. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    static double a_batch = 0, a_samp = 0, a_rel = 0, a_iss = 0;
    static long   n_pass = 0;

    /* Pass 0, then rounds 2..rounds: round 1 has no pass of its own. */
    for (int rd = 0; rd <= rounds; rd += rd == 0 ? 2 : 1) {
        if (rd > 0 && n <= 0) break;
        const auto tA = std::chrono::steady_clock::now();
        const RadBatch* db = sched_.serial_batch(rd, step);
        if (!db) { if (rd == 0) continue; break; }
        /* Pass 0 is the history pass, writing the head's own K and V (nothing else does). It is
         * also draft round 1 for drafting rows, whose inputs are the last row of their history run
         * (RadBatch::draft_out_ids), so it ends in the lm_head over those rows. Round r >= 2 embeds
         * round r-1's proposal, which the advance takes from the proposal buffer on the card. */
        const int drafted = rd == 0 ? (int)db->n_draft_out : n;
        RAD_TRY(advance_all(rd == 0 ? ADV_HIST : ADV_ROUND, rd, rd > 0));
        const auto tB = std::chrono::steady_clock::now();

        /* Greedy, not the request's sampler: the target verifies against its own draw
         * (core/sample/accept.h), so sampling a draft would spend the request's RNG stream and
         * lower acceptance. A head with its own proposal buffer samples nothing (a zero-row
         * chain). */
        for (auto& rk : ranks_) {
            int s = rk->sampler.build_greedy(drafter_.proposal ? 0 : drafted);
            if (s < 0) {
                RAD_ERR("drafter '%s': build_greedy: %s", drafter_.name, rad_strerror(s));
                return s;
            }
        }

        const auto tC = std::chrono::steady_clock::now();
        issue_what_.store(kIssueAll, std::memory_order_release);
        step_batch_.store(db, std::memory_order_release);
        /* Timed separately: the first crossing releases the parked ranks (the wake), the second
         * waits for them to finish issuing (the issue). */
        barrier_->arrive_and_wait();
        const auto tC2 = std::chrono::steady_clock::now();
        barrier_->arrive_and_wait();
        const auto tD = std::chrono::steady_clock::now();

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            RAD_ERR("drafter '%s': pass %d of step %d failed: %s -- the engine cannot continue",
                    drafter_.name, rd, step, rad_strerror(st));
            return st;
        }
        if (stg) {
            using us = std::chrono::duration<double, std::micro>;
            a_batch += us(tB - tA).count();
            a_samp  += us(tC - tB).count();
            a_rel   += us(tC2 - tC).count();
            a_iss   += us(tD - tC2).count();
            if (++n_pass % 400 == 0)
                RAD_INFO("draft: %ld passes; batch %.1f, sampler %.1f, release %.1f, issue %.1f us "
                         "a pass", n_pass, a_batch / (double)n_pass, a_samp / (double)n_pass,
                         a_rel / (double)n_pass, a_iss / (double)n_pass);
        }
        if (rd > 0) serial_done_ = rd;
        else if (drafted > 0) serial_done_ = 1;
    }
    if (serial_done_ <= 0 || n <= 0) return RAD_OK;

    /* The last round's proposal into the slots, then rank 0's slots back to the host. Only the
     * drafting rows: at depth 1 the last pass is the history pass, whose later rows only carried
     * history (Scheduler::serial_batch). */
    RAD_TRY(advance_all(ADV_TAKE, serial_done_, true, n));
    Rank& r0 = *ranks_[0];
    if (mtp_couple_) {
        /* Rounds 1..done of the drafting rows, on the same stream as the slots below. */
        const void* state = r0.ctx.buf_ptr(couple_state_buf_);
        if (!state || serial_done_ > (int)drafter_.depth) return RAD_E_STATE;
        const int64_t pitch = couple_rows_ * (int64_t)sizeof(RadMtpCoupleState);
        RAD_TRY(rad_memcpy_2d_async(couple_readback_, pitch, state, pitch,
                                    (int64_t)n * (int64_t)sizeof(RadMtpCoupleState), serial_done_,
                                    r0.ctx.stream()));
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             (int64_t)cfg_.max_seqs * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    return RAD_OK;
}

/* After commit: check the host's acceptance against the card's, publish the proposals through
 * set_draft, and move the history watermark. The card's acceptance positioned every draft pass,
 * so a disagreement is a defect and the step is refused. */
int Engine::finish_serial_drafter(const StepOut& so) {
    if (!serial_drafting() || serial_rounds_ <= 0) return RAD_OK;
    const StepPlan& plan = sched_.plan();
    if (serial_done_ > 0 && serial_rows_ > 0) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the draft passes ran from "
                        "the card's", drafter_.name, S.acc, S.tok[0],
                        (unsigned long long)e.seq, so.accepted[i], so.token[i]);
                return RAD_E_STATE;
            }
        }
    }
    sched_.serial_end(serial_done_);
    if (serial_done_ <= 0 || serial_rows_ <= 0) return RAD_OK;

    Rank& r0 = *ranks_[0];
    const int rounds = serial_rounds_, done = serial_done_;
    draft_out_.assign((size_t)serial_rows_ * (size_t)rounds, 0);
    for (int i = 0; i < serial_rows_; ++i) {
        const StepSlot& S = slots_host_[serial_row_[(size_t)i].card];
        for (int rd = 1; rd <= done; ++rd)
            draft_out_[(size_t)i * (size_t)rounds + (size_t)(rd - 1)] = S.tok[rd];
    }
    for (int i = 0; i < serial_rows_; ++i) {
        /* No draft for a request the sampler will not speculate on (a constraining grammar that
         * cannot snapshot its state); the sampler would refuse the next step otherwise. */
        if (!r0.sampler.allows_speculation(serial_row_[(size_t)i].seq)) continue;
        const uint64_t seq = serial_row_[(size_t)i].seq;
        const int rc = sched_.set_draft(seq, &draft_out_[(size_t)i * (size_t)rounds], done);
        if (!mtp_couple_) continue;
        /* Bound only for a request still running: one this commit finished, or whose draft the
         * scheduler refused, binds nothing, and set_mtp_couple(..., 0) clears an earlier step's
         * states (RAD_E_NOTFOUND for a request the sampler already dropped).
         *
         * The position is the committed output length after this commit, the n_out the next
         * build_step reads. It comes from the scheduler's commit snapshot, not the plan's Request
         * pointer, which reap() may already have freed (sched/mtp_couple_bind.h). */
        MtpCoupleBindPoint bp;
        bp.found = sched_.committed_seq(seq, &bp.n_out, &bp.live);
        if (!bp.found)
            RAD_WARN("MTP coupled: serial row for sequence %llu is not in the committed step; "
                     "clearing its coupling", (unsigned long long)seq);
        int n_bound = 0, n_malformed = 0;
        std::string why;
        const int bs = mtp_couple_bind_rounds(
            bp, couple_draw_stage_[(size_t)i], &couple_readback_[(size_t)i], (int)couple_rows_,
            done, slots_host_[serial_row_[(size_t)i].card], meta_.n_vocab, couple_bound_,
            &n_bound, &why, &n_malformed);
        if (bs < 0) { RAD_ERR("%s", why.c_str()); return bs; }
        if (n_malformed > 0 && !couple_malformed_note_) {
            couple_malformed_note_ = true;
            RAD_WARN("MTP coupled: sequence %llu: %d draft round(s) had a shortlist with no valid "
                     "Q (non-finite score, duplicate id or no live entry); those rounds keep the "
                     "greedy proposal and the ordinary verify (logged once)",
                     (unsigned long long)seq, n_malformed);
        }
        for (auto& rk : ranks_) {
            const int st = rk->sampler.set_mtp_couple(seq, couple_bound_,
                                                      rc == RAD_OK ? n_bound : 0);
            if (st < 0 && st != RAD_E_NOTFOUND) return st;
        }
    }
    return RAD_OK;
}

/* One line, once, at the first coupled verify that completed. It reads the snapshot build_step
 * froze for the step whose wait just returned (sample/mtp_couple_evidence.h), which the
 * drafter's build_greedy does not clear, and checks that run() issued the verify for that build.
 * Sequences are re-checked as Running after the wait. Request numbers, the row count and the
 * kernel name only; a host-domain row is labelled as such. */
void Engine::couple_verify_evidence(int step) {
    if (!mtp_couple_ && !dflash_couple_) return;
    Sampler& smp = ranks_[0]->sampler;
    // Diagnostic strictness: prove every sampled model proposal carried its actual law.
    // The default path may legitimately have an uncoupled prompt-lookup fallback.
    if (dflash_couple_ && std::getenv("RADIANCE_DEBUG_DFLASH_STRICT_BIND")) {
        const auto coverage = dflash_couple_coverage(smp.couple_build(), step,
            [this](uint64_t seq) { return sched_.running(seq); });
        if (coverage.drafts > 0 || coverage.discarded > 0)
            std::fprintf(stderr, "dflash_coupling_coverage step=%d drafts=%lld bound=%lld discarded=%lld\n",
                         step, (long long)coverage.drafts, (long long)coverage.bound,
                         (long long)coverage.discarded);
    }
    if (couple_evidence_) return;
    const rad_op op = smp.staged_couple_op();
    const MtpCoupleEvidence ev = mtp_couple_evidence(
        smp.couple_build(), step, ranks_[0]->ctx.op_domain(op),
        [this](uint64_t seq) { return sched_.running(seq); });
    if (ev.rows <= 0 || smp.staged_couple_issued_step() != step) return;
    const char* kernel = ranks_[0]->ctx.ip_kernel_name(op);
    if (ev.device) {
        couple_evidence_ = true;
        RAD_INFO("%s coupled verify completed: step %d, %lld bound row(s) over request(s) [%s], "
                 "kernel %s, domain device", dflash_couple_ ? "DFlash2" : "MTP", step,
                 (long long)ev.rows, ev.seqs.c_str(), kernel);
    } else if (!couple_host_note_) {
        couple_host_note_ = true;
        RAD_INFO("MTP coupled verify completed on the host domain: step %d, %lld bound row(s) over "
                 "request(s) [%s], kernel %s -- not device evidence", step, (long long)ev.rows,
                 ev.seqs.c_str(), kernel);
    }
}

/* --draft-coupling: the draw for every drafting row, before any serial pass reads it.
 *
 * The coordinate is the pre-commit output size, which strictly grows between two steps that draft
 * one request, so (base, round) never repeats a draft stream. The card is the slot the advance
 * writes; the propose op keeps the greedy proposal for a row whose draw names another card. The
 * rule is sched/mtp_couple_plan.h. */
int Engine::stage_couple_draws(int n) {
    std::string why;
    const int stg = mtp_couple_plan_stage(sched_.plan(),
                                          (int)(cfg_.max_seqs > 0 ? cfg_.max_seqs : 1),
                                          serial_row_.data(), n, &couple_by_card_,
                                          couple_draw_stage_, &why);
    if (stg < 0) {
        RAD_ERR("MTP coupled: %s", why.c_str());
        return stg;
    }
    for (auto& rk : ranks_) {
        void* dst = rk->ctx.buf_ptr(couple_draws_buf_);
        if (!dst) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(dst, couple_draw_stage_,
                                 n * (int64_t)sizeof(RadMtpCoupleDraw), rk->ctx.stream()));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the block driver
 *
 * RAD_DRAFT_BLOCK (block diffusion, e.g. DFlash2): one backbone pass over `block` positions (an
 * anchor and `block - 1` masked slots) proposes `depth` tokens at once, with no rounds. `block` is
 * the drafter's own: depth + 1 when the anchor row predicts nothing, depth when it does
 * (rad_builder.h). Two passes:
 *
 *   Context pass: mirrors the trunk step just run. The drafter projects the trunk's tapped hidden
 *   states and stores K and V for those positions in its own cache, over exactly the trunk's rows
 *   in order.
 *
 *   Query pass: the drafter's layers over the block fill every masked position. Its own selector
 *   writes the tokens to the plugin's `proposal` buffer, which is why RAD_DRAFT_BLOCK requires
 *   one.
 *
 * Proposals go out through set_draft() like every other.
 *
 * Both passes are queued behind the step before its readback, from the card's acceptance, as the
 * serial driver's are (sched/advance.h), so the next step can be issued ahead of the commit.
 */

/* One drafter pass through the barrier. Neither pass samples (no logits in the context pass; the
 * query pass has its own selector), so the sampler chain is zero rows. */
int Engine::block_pass(const RadBatch* db, const char* what, int step) {
    for (auto& rk : ranks_) {
        int s = rk->sampler.build_greedy(0);
        if (s < 0) {
            RAD_ERR("drafter '%s': build_greedy: %s", drafter_.name, rad_strerror(s));
            return s;
        }
    }
    issue_what_.store(kIssueAll, std::memory_order_release);
    step_batch_.store(db, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int s = step_status_.load(std::memory_order_acquire);
    if (s < 0)
        RAD_ERR("drafter '%s': %s pass of step %d failed: %s -- the engine cannot continue",
                drafter_.name, what, step, rad_strerror(s));
    /* Probe after each pass; by the step loop's dump these buffers hold stale values. */
    if (s >= 0) dump_buffers(ranks_[0]->ctx, step, what);
    return s;
}

bool Engine::block_drafting() const {
    return drafter_.kind == RAD_DRAFT_BLOCK && drafter_.depth > 0;
}

/* Query rows are sequence-major, with `steps` rows per BlockRow. Snapshot buffers are
 * persistent and the copies precede readback on the same stream. This path is TP1 only. */
int Engine::capture_dflash_diag(int generation, int n, int steps) {
    if (ranks_.size() != 1 || n <= 0 || steps <= 0) return RAD_E_UNSUPPORTED;
    Ctx& ctx = ranks_[0]->ctx;
    const Program& p = *ctx.program();
    std::vector<int32_t> planes[2];
    void* sources[2] = {};
    const char* names[2] = { "df_diag_coarse", "df_diag_rerank" };
    const size_t count = (size_t)n * (size_t)steps * 32;
    for (int k = 0; k < 2; ++k) {
        const BufferInfo* found = nullptr;
        size_t handle = 0;
        for (size_t i = 1; i < p.buffers.size(); ++i) {
            const auto& b = p.buffers[i];
            const std::string suffix = std::string(".") + names[k];
            if (b.name == names[k] || (b.name.size() > suffix.size() &&
                b.name.compare(b.name.size() - suffix.size(), suffix.size(), suffix) == 0)) {
                if (found) return RAD_E_STATE;
                found = &b; handle = i;
            }
        }
        if (!found || found->decl.dtype != RAD_I32 || found->decl.rank != 2 ||
            found->decl.shape[1] != 32 || found->bytes < (int64_t)(count * sizeof(int32_t)))
            return RAD_E_STATE;
        sources[k] = ctx.buf_ptr((rad_buf)handle);
        if (!sources[k]) return RAD_E_STATE;
        planes[k].resize(count);
    }
    for (int k = 0; k < 2; ++k) {
        const int rc = rad_memcpy_async(planes[k].data(), sources[k],
                                        (int64_t)(count * sizeof(int32_t)), ctx.stream());
        if (rc < 0) {
            /* Drain even on failure: an earlier copy still owns its host destination. */
            (void)rad_stream_sync(ctx.stream());
            return rc;
        }
    }
    RAD_TRY(rad_stream_sync(ctx.stream()));
    for (int i = 0; i < n; ++i) {
        DflashDiagRow d;
        d.generation = generation;
        const size_t begin = (size_t)i * (size_t)steps * 32;
        const size_t end = begin + (size_t)steps * 32;
        d.coarse.assign(planes[0].begin() + begin, planes[0].begin() + end);
        d.reranked.assign(planes[1].begin() + begin, planes[1].begin() + end);
        if (!dflash_diag_next_.emplace(block_row_[(size_t)i].seq, std::move(d)).second)
            return RAD_E_STATE;
    }
    return RAD_OK;
}

/* Instrumented one-block-per-request capture, used only by the branch shadow study. Reads
 * actual query features and codebook rows, then computes every predecessor/candidate edge with
 * the device's FP32 wave reduction order. No score from a wrong prefix is treated as a target
 * outcome. The subsequent target oracle must evaluate each branch independently. */
int Engine::capture_dflash_forest(int generation, int n, int steps, const RadBatch* query) {
    if (!std::getenv("RADIANCE_DEBUG_DFLASH_FOREST_DIR")) return RAD_OK;
    if (!dflash_couple_ || ranks_.size() != 1 || !query) return RAD_E_UNSUPPORTED;
    size_t after = 64;
    if (const char* text = std::getenv("RADIANCE_DEBUG_DFLASH_FOREST_AFTER")) {
        char* end = nullptr;
        const long value = std::strtol(text, &end, 10);
        if (end == text || *end || value < 1 || value > 1048576) return RAD_E_INVAL;
        after = (size_t)value;
    }
    bool wanted = false;
    for (int i = 0; i < n; ++i) for (const auto& e : sched_.plan().e)
        if (e.seq == block_row_[i].seq && e.req && e.req->output.size() >= after &&
            !dflash_forest_seen_.count(e.seq)) wanted = true;
    if (!wanted) return RAD_OK;
    Ctx& ctx = ranks_[0]->ctx;
    // Every early exit drains queued reads before their vector destinations can be destroyed.
    struct Drain { RadStream stream; ~Drain() { (void)rad_stream_sync(stream); } };
    const Program& prog = *ctx.program();
    auto suffix = [](const std::string& name,const char* end) {
        const size_t len = std::strlen(end);
        return name == end || (name.size() > len && name[name.size()-len-1] == '.' &&
                               name.compare(name.size()-len,len,end) == 0);
    };
    auto buffer = [&](const char* name) -> rad_buf {
        for (size_t i = 1; i < prog.buffers.size(); ++i)
            if (suffix(prog.buffers[i].name,name)) return (rad_buf)i;
        return 0;
    };
    auto weight = [&](const char* name) -> rad_weight {
        for (size_t i = 1; i < prog.weights.size(); ++i)
            if (suffix(prog.weights[i].name,name)) return (rad_weight)i;
        return 0;
    };
    const rad_buf cb = buffer("df_cand"), ub = buffer("df_unary"), hb = buffer("df_hp");
    const rad_weight pw = weight("dflash.sel_pred"), sw = weight("dflash.sel_succ");
    if (!cb || !ub || !hb || !pw || !sw) return RAD_E_STATE;
    const int K = 16, R = (int)prog.buffers[hb].decl.shape[1];
    const int cp = (int)prog.buffers[cb].decl.shape[1];
    if (R != 256 || cp < K || prog.weights[pw].decl.dtype != RAD_BF16 ||
        prog.weights[sw].decl.dtype != RAD_BF16) return RAD_E_UNSUPPORTED;
    std::vector<int32_t> candidates(n*steps*K), anchors(query->n_tok);
    std::vector<float> unary(n*steps*K);
    if (prog.buffers[hb].decl.dtype != RAD_F32) return RAD_E_UNSUPPORTED;
    std::vector<float> hp(n*steps*R);
    std::vector<RadDflashCoupleState> states(steps*dflash_couple_rows_);
    std::map<int32_t,std::vector<uint16_t>> predecessor,successor;
    Drain drain{ctx.stream()};
    RAD_TRY(rad_memcpy_2d_async(candidates.data(),K*4,ctx.buf_ptr(cb),cp*4,K*4,n*steps,ctx.stream()));
    RAD_TRY(rad_memcpy_2d_async(unary.data(),K*4,ctx.buf_ptr(ub),cp*4,K*4,n*steps,ctx.stream()));
    RAD_TRY(rad_memcpy_async(hp.data(),ctx.buf_ptr(hb),hp.size()*sizeof(float),ctx.stream()));
    RAD_TRY(rad_memcpy_async(anchors.data(),query->token_ids,anchors.size()*4,ctx.stream()));
    RAD_TRY(rad_memcpy_async(states.data(),ctx.buf_ptr(dflash_state_buf_),
                             states.size()*sizeof(states[0]),ctx.stream()));
    RAD_TRY(rad_stream_sync(ctx.stream()));
    for (int32_t id : candidates) { predecessor[id].resize(R); successor[id].resize(R); }
    const int block = (int)(query->n_tok/n);
    for (int i = 0; i < n; ++i) predecessor[anchors[i*block]].resize(R);
    const auto* pred = (const uint16_t*)ctx.weight_ptr(pw);
    const auto* succ = (const uint16_t*)ctx.weight_ptr(sw);
    if (!pred || !succ) return RAD_E_STATE;
    for (auto& kv : predecessor) {
        if (kv.first < 0 || kv.first >= meta_.n_vocab) return RAD_E_STATE;
        RAD_TRY(rad_memcpy_async(kv.second.data(),pred+(int64_t)kv.first*R,R*2,ctx.stream()));
    }
    for (auto& kv : successor)
        RAD_TRY(rad_memcpy_async(kv.second.data(),succ+(int64_t)kv.first*R,R*2,ctx.stream()));
    RAD_TRY(rad_stream_sync(ctx.stream()));
    auto f32 = [](uint16_t bf) { uint32_t u = (uint32_t)bf<<16; float x; std::memcpy(&x,&u,4); return x; };
    for (int s = 0; s < n; ++s) {
        const uint64_t seq = block_row_[s].seq;
        const Request* request = nullptr;
        for (const auto& e : sched_.plan().e) if (e.seq == seq) request = e.req;
        if (!request || request->output.size() < after || dflash_forest_seen_.count(seq)) continue;
        DflashForestRow data;
        data.generation = generation; data.anchor = anchors[s*block];
        int actual_predecessor = data.anchor;
        for (int pos = 0; pos < steps; ++pos) {
            const int row = s*steps+pos;
            data.candidates.emplace_back(candidates.begin()+row*K,candidates.begin()+(row+1)*K);
            data.scores.emplace_back();
            const auto parents = pos ? data.candidates[pos-1] : std::vector<int32_t>{data.anchor};
            for (int parent : parents) {
                std::vector<float> scores(K);
                for (int c = 0; c < K; ++c) {
                    const auto& a = predecessor.at(parent);
                    const auto& b = successor.at(candidates[row*K+c]);
                    float lanes[32]{};
                    for (int lane = 0; lane < 32; ++lane) for (int r = lane; r < R; r += 32) {
                        volatile float gated = f32(a[r])*hp[row*R+r];
                        volatile float product = gated*f32(b[r]);
                        lanes[lane] += product;
                    }
                    for (int mask = 16; mask; mask /= 2) {
                        float old[32]; std::copy(lanes,lanes+32,old);
                        for (int lane = 0; lane < 32; ++lane) lanes[lane] = old[lane]+old[lane^mask];
                    }
                    scores[c] = unary[row*K+c]+lanes[0];
                }
                if (parent == actual_predecessor && !request->sp.greedy()) {
                    RadDflashCoupleState reference{};
                    const float maximum = *std::max_element(scores.begin(),scores.end());
                    float scaled[16];
                    for (int c = 0; c < K; ++c) scaled[c]=(scores[c]-maximum)/request->sp.temp;
                    if (!rad_mtp_couple_build_q(data.candidates[pos].data(),scaled,meta_.n_vocab,&reference))
                        return RAD_E_STATE;
                    const auto& state = states[pos*dflash_couple_rows_+s];
                    for (int c = 0; c < reference.count; ++c) {
                        double got = 0;
                        for (int j = 0; j < state.count; ++j)
                            if (state.ids[j] == reference.ids[c]) got=state.q[j];
                        data.q_error=std::max(data.q_error,std::abs(reference.q[c]-got));
                    }
                }
                data.scores.back().push_back(std::move(scores));
            }
            actual_predecessor=states[pos*dflash_couple_rows_+s].x;
        }
        if (data.q_error > 1e-6) return RAD_E_STATE;
        dflash_forest_pending_.emplace(seq,std::move(data));
        dflash_forest_seen_.insert(seq);
    }
    return RAD_OK;
}

int Engine::dump_dflash_forest(const StepEntry& e,const int32_t* emitted,int count,int step) {
    auto it=dflash_forest_pending_.find(e.seq);
    if (it==dflash_forest_pending_.end()) return RAD_OK;
    if (!e.req || it->second.generation!=step || count<1) return RAD_E_STATE;
    const Request& r=*e.req;
    std::vector<int32_t> prefix=r.prompt;
    prefix.insert(prefix.end(),r.output.begin(),r.output.end());
    prefix.insert(prefix.end(),emitted,emitted+count);
    const auto& data=it->second;
    if (prefix.back()!=data.anchor) return RAD_E_STATE;
    const auto j=nlohmann::json{{"format","radiance-dflash-forest-1"},{"seq",e.seq},{"step",step},
        {"prefix",prefix},{"anchor",data.anchor},{"candidate_rows",data.candidates},
        {"scores",data.scores},{"max_q_error",data.q_error},
        {"eos_tokens",vocab_ ? vocab_->eog() : std::vector<int32_t>{}},
        {"sampler",{{"temperature",r.sp.temp},{"top_k",r.sp.top_k},{"top_p",r.sp.top_p}}}};
    const char* dir=std::getenv("RADIANCE_DEBUG_DFLASH_FOREST_DIR");
    if (!dir) return RAD_E_STATE;
    const std::string path=std::string(dir)+"/seq-"+std::to_string(e.seq)+"-step-"+
                            std::to_string(step)+".json";
    FILE* f=std::fopen(path.c_str(),"wx");
    if (!f) return RAD_E_IO;
    const std::string body=j.dump(2);
    const bool written=std::fwrite(body.data(),1,body.size(),f)==body.size();
    const int close_status=std::fclose(f);
    if (!written || close_status) return RAD_E_IO;
    dflash_forest_pending_.erase(it);
    return RAD_OK;
}

/* Both passes behind the step, without waiting. After the trunk's ranks join, the acceptance runs
 * on every rank (ADV_ACCEPT), leaving each sequence's anchor and committed end in its StepSlot. The context pass mirrors the trunk step, whose positions the host knows.
 * The query pass's rows are device rows that the card positions at the committed end (ADV_BLOCK),
 * and its proposals go into the slots behind the anchor (ADV_BTAKE): exactly the token row the
 * next verify reads (ADV_TRUNK), so the step issued ahead verifies them with no host round trip.
 * collect_step's wait covers both passes and the slots' readback. */
void Engine::block_shape(int* block, int* steps) {
    *steps = drafter_.depth;
    /* The row count is the drafter's (defaulted and checked by declare_drafter). */
    *block = drafter_.block > 0 ? (int)drafter_.block : drafter_.depth + 1;
    /* Its short block under load (rad_drafter_short_block): the same anchor convention, so as many
     * fewer proposals as rows. The load is the step just run's, which the next step, the one these
     * proposals are for, mostly repeats (Scheduler::short_block_on). */
    if (drafter_short_ <= 0) return;
    short_on_ = Scheduler::short_block_on(short_on_, sched_.decoded_seqs(), cfg_.draft_short_from);
    if (short_on_) {
        *steps -= *block - (int)drafter_short_;
        *block  = (int)drafter_short_;
    }
}

int Engine::issue_forest_proposal(const RadBatch* query, int rows, int steps) {
    block_forest_=false;
    if (cfg_.dflash_mode!="forest" || rows!=1 || steps!=7 || !query || query->n_tok!=8)
        return RAD_OK;
    const Request* request=nullptr;
    for(const auto& e:sched_.plan().e)if(e.seq==block_row_[0].seq)request=e.req;
    if(!request)return RAD_E_STATE;
    const auto& sp=request->sp;
    if(sp.rep_penalty!=1.f || sp.freq_penalty!=0.f || sp.pres_penalty!=0.f ||
       sp.dry_multiplier!=0.f || sp.xtc_probability!=0.f || !sp.grammar.empty() ||
       sp.thinking_budget>=0 || sp.n_probs>=0 || sp.ngram_ban_n>0 || sp.grammar_program ||
       !sp.grammar_triggers.empty() || !request->stop.empty() ||
       !request->may_speculate || (request->max_tokens>0 &&
       request->max_tokens-(int64_t)request->output.size()<16)) {
        static bool announced=false;
        if(!announced){RAD_INFO("Forest linear fallback: greedy=%d rep=%g freq=%g pres=%g dry=%g xtc=%g "
            "grammar=%d thinking_budget=%d logprobs=%d ngram=%d stops=%zu may_speculate=%d room=%lld",
            sp.greedy(),sp.rep_penalty,sp.freq_penalty,sp.pres_penalty,sp.dry_multiplier,
            sp.xtc_probability,!sp.grammar.empty(),sp.thinking_budget,sp.n_probs,sp.ngram_ban_n,
            request->stop.size(),request->may_speculate,
            (long long)(request->max_tokens-(int64_t)request->output.size()));announced=true;}
        return RAD_OK;
    }
    // Bootstrap policy uses committed history only, before inspecting any new
    // proposal. Reserve three out of four low-yield opportunities for the full
    // chain while measuring early-fork value. Root admission is a second gate.
    if(forest_policy_seq_!=request->id || forest_policy_rounds_<3 || forest_chain_yield_>=4.25)
        return RAD_OK;
    if((forest_policy_probes_++ % 4)!=0) return RAD_OK;
    // Diagnostic control: keep the established drafter's exact linear proposal,
    // but verify/commit it through every forest route. Never a throughput mode.
    if (sp.greedy() && std::getenv("RADIANCE_DEBUG_FOREST_CHAIN")) {
        forest_readback_[0]=1;forest_readback_[1]=-1;
        for(int i=1;i<8;++i)forest_readback_[i+1]=i-1;
        block_forest_=true;
        return RAD_OK;
    }
#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP
    Rank& r=*ranks_[0];const Program& prog=r.program;
    auto suffix=[](const std::string& name,const char* tail){
        size_t n=std::strlen(tail);return name==tail || (name.size()>n &&
        name[name.size()-n-1]=='.' && name.compare(name.size()-n,n,tail)==0);};
    auto buffer=[&](const char* name)->rad_buf {
        for(size_t i=1;i<prog.buffers.size();++i)
            if(suffix(prog.buffers[i].name,name))return (rad_buf)i;
        return 0;
    };
    auto weight=[&](const char* name)->rad_weight {
        for(size_t i=1;i<prog.weights.size();++i)
            if(suffix(prog.weights[i].name,name))return (rad_weight)i;
        return 0;
    };
    const auto cb=buffer("df_cand"),ub=buffer("df_unary"),hb=buffer("df_hp");
    const auto pw=weight("dflash.sel_pred"),sw=weight("dflash.sel_succ");
    if(!cb||!ub||!hb||!pw||!sw)return RAD_E_STATE;
    const auto& hd=prog.buffers[hb].decl;
    if(hd.rank!=2 || hd.shape[1]!=256 || (hd.dtype!=RAD_F32 && hd.dtype!=RAD_BF16) ||
       prog.weights[pw].decl.dtype!=RAD_BF16 || prog.weights[sw].decl.dtype!=RAD_BF16)
        return RAD_E_UNSUPPORTED;
    ForestProposalArgs a;
    a.ids=(const int32_t*)r.ctx.buf_ptr(cb);a.unary=(const float*)r.ctx.buf_ptr(ub);
    a.hp=r.ctx.buf_ptr(hb);a.anchor=query->token_ids;
    a.pred=(const uint16_t*)r.ctx.weight_ptr(pw);a.succ=(const uint16_t*)r.ctx.weight_ptr(sw);
    a.packet=(ForestDevicePacket*)r.ctx.buf_ptr(r.forest_packet);a.status=(int32_t*)r.ctx.buf_ptr(r.forest_status);
    a.parents=(int32_t*)r.ctx.buf_ptr(r.forest_parents);
    a.output=(int32_t*)r.ctx.buf_ptr(drafter_.proposal);a.vocab=meta_.n_vocab;
    a.cand_ld=prog.buffers[cb].decl.shape[1];a.hp_f32=hd.dtype==RAD_F32;
    a.sequence=request->id;a.seed=sp.seed;a.base=dflash_draw_stage_[0].draw.base;
    a.temperature=sp.greedy()?0.f:sp.temp;
    if(!sp.greedy()) {
        // Routing uses only earlier committed rounds. Sparse exploration keeps
        // unknown/stale depths observable; it never examines current samples.
        const int attempt=(forest_policy_probes_-1)/4;
        if(attempt%8==0)a.policy_fork=(attempt/8)%5;
        else {
            double best=forest_tail_reach_;
            for(int depth=0;depth<5;++depth){
                const double value=forest_observations_[depth]>=2?forest_bonus_gain_[depth]:0.;
                if(value>best){best=value;a.policy_fork=depth;}
            }
            if(a.policy_fork<0)return RAD_OK;
        }
    }

    if(rad_forest_proposal_launch(&a,(void*)r.ctx.stream())!=0)return RAD_E_DEVICE;
    RAD_TRY(rad_memcpy_async(forest_readback_,a.status,4,r.ctx.stream()));
    RAD_TRY(rad_memcpy_async(forest_readback_+1,a.parents,8*4,r.ctx.stream()));
    block_forest_=true;
    static bool announced=false;
    if(!announced){RAD_INFO("Forest proposal LIVE: conditional root admission, full chain or early alternate continuation");announced=true;}
    return RAD_OK;
#else
    return RAD_E_UNSUPPORTED;
#endif
}

int Engine::commit_forest_device(StepOut& so) {
    so.forest_feedback_depth=-1;so.forest_feedback_bonus=0;so.forest_feedback_sequence=0;
    if (!sched_.plan().spec_is_tree) return RAD_OK;
    static bool announced=false;
    if(!announced){RAD_INFO("Forest verification LIVE: ancestor-only target pass and selected-path state commit");announced=true;}
    if (ranks_.size()!=1) return RAD_E_UNSUPPORTED;
    Rank& r = *ranks_[0];
    const RadBatch* b = sched_.batch_for(0);
    if (!b || !b->spec_parent || !r.forest_accept || !r.forest_selected) return RAD_E_STATE;
    AdvanceArgs a = sched_.advance_args(0);
    a.mode=ADV_FOREST;a.st=r.step_slots;a.eog=r.eog;a.n_eog=r.n_eog;
    a.src=static_cast<const int32_t*>(r.ctx.buf_ptr(r.tok_buf));
    a.forest_output=static_cast<int32_t*>(r.ctx.buf_ptr(r.tok_buf));
    a.forest_parent=b->spec_parent;
    a.forest_accept=static_cast<int32_t*>(r.ctx.buf_ptr(r.forest_accept));
    a.forest_selected=static_cast<int32_t*>(r.ctx.buf_ptr(r.forest_selected));
    const auto& entry=sched_.plan().e[0];
    if(!entry.req) return RAD_E_STATE;
    if(entry.req->sp.greedy()) {
        RAD_TRY(step_advance(a,r.ctx.stream()));
    } else {
        // RRS already published the compact selected path. Never overwrite it
        // with the greedy verifier. Fail before persistent state mutation.
        const bool calibrate=std::getenv("RADIANCE_DEBUG_FOREST_ROUNDS")!=nullptr;
        RAD_TRY(rad_memcpy_async(forest_readback_,r.ctx.buf_ptr(r.forest_status),36,r.ctx.stream()));
        RAD_TRY(rad_stream_sync(r.ctx.stream()));
        if(forest_readback_[0]!=0) return RAD_E_STATE;
        // The next proposal reuses forest_readback_; retain this step's immutable
        // feedback before any proposal status/parent readback can overwrite it.
        so.forest_feedback_sequence=entry.seq;
        so.forest_feedback_depth=forest_readback_[1];
        std::memcpy(&so.forest_feedback_bonus,forest_readback_+2,sizeof(float));
        if(calibrate){
            float overlap[8];std::memcpy(overlap,forest_readback_+1,sizeof overlap);
            RAD_INFO("Forest feedback depth=%d bonus_gain=%g block_weight=%g alternate_continuation=%g support=%g",
                     forest_readback_[1],overlap[1],overlap[2],overlap[6],overlap[7]);
        }
    }
    RadBatch commit=*b;commit.spec_commit=1;commit.spec_selected=a.forest_selected;
    RAD_TRY(r.ctx.run_step(&commit));
    r.ctx.finish_auxiliary_issues();
    return RAD_OK;
}

int Engine::issue_block_drafter(int step, StepOut& so) {
    block_rows_ = 0;
    block_forest_ = false;
    dflash_diag_next_.clear();
    if (!block_drafting()) return RAD_OK;

    RAD_TRY(commit_forest_device(so));
    RAD_TRY(advance_all(ADV_ACCEPT, 0, false));
    /* The sampled ids before either pass, as the serial driver reads them. */
    RAD_TRY(collect_issue(so));

    /* The short block too (block_shape): its query pass is a shorter batch the card positions
     * the same way, its proposals the front of each row at the drafter's pitch (ADV_BTAKE), and
     * the step issued ahead verifies that many (issue_ahead). */
    int block = 0, steps = 0;
    block_shape(&block, &steps);
    block_steps_ = steps;
    block_row_.resize((size_t)cfg_.max_seqs);
    const int n = sched_.block_begin(block, steps, (int)drafter_.window, drafter_.mask_token,
                                     block_row_.data(), (int)block_row_.size(), /*on_card=*/true);

    /* The context pass runs even when nothing drafts: a mid-prompt sequence has hidden states the
     * drafter will need, and skipping would leave a permanent hole in its cache. */
    if (const RadBatch* cb = sched_.block_context(step)) RAD_TRY(block_pass(cb, "context", step));
    sched_.draft_snapshot_after_context(ranks_[0]->ctx.stream());
    if (n <= 0) return RAD_OK;
    const RadBatch* qb = sched_.block_query(step);
    if (!qb) return RAD_OK;
    if (dflash_couple_) {
        for (int i = 0; i < n; ++i) {
            const auto& row = block_row_[(size_t)i];
            const StepEntry* found = nullptr;
            for (const auto& e : sched_.plan().e)
                if (e.seq == row.seq && e.card == row.card) { found = &e; break; }
            if (!found || !found->req) return RAD_E_STATE;
            const Request& r = *found->req;
            dflash_draw_stage_[i] = {{r.sp.seed, (uint64_t)r.output.size(), row.seq,
                                       row.card, r.sp.greedy() ? 0u : 1u}, r.sp.temp, r.sp.top_p};
        }
        RAD_TRY(rad_memcpy_async(ranks_[0]->ctx.buf_ptr(dflash_draws_buf_), dflash_draw_stage_,
                                 n * sizeof(RadDflashCoupleDraw), ranks_[0]->ctx.stream()));
    }
    RAD_TRY(advance_all(ADV_BLOCK, 0, false));
    RAD_TRY(block_pass(qb, "query", step));
    RAD_TRY(capture_dflash_forest(step,n,steps,qb));
    if (std::getenv("RADIANCE_DEBUG_DFLASH_FIRST_REJECTION"))
        RAD_TRY(capture_dflash_diag(step, n, steps));
    RAD_TRY(issue_forest_proposal(qb,n,steps));
    RAD_TRY(advance_all(ADV_BTAKE, steps, true, n));
    Rank& r0 = *ranks_[0];
    if (dflash_couple_) {
        const int64_t pitch = dflash_couple_rows_ * sizeof(RadDflashCoupleState);
        RAD_TRY(rad_memcpy_2d_async(dflash_readback_, pitch, r0.ctx.buf_ptr(dflash_state_buf_),
                                    pitch, n * sizeof(RadDflashCoupleState), steps,
                                    r0.ctx.stream()));
    }
    RAD_TRY(rad_memcpy_async(slots_host_, r0.step_slots,
                             (int64_t)cfg_.max_seqs * (int64_t)sizeof(StepSlot), r0.ctx.stream()));
    block_rows_ = n;
    return RAD_OK;
}

/* After commit: check the host's acceptance against the card's, which positioned the query pass
 * (a disagreement is a defect and the step is refused, as in finish_serial_drafter), move the
 * drafter's filled range, and publish each row's proposal from the slots. */
int Engine::finish_block_drafter(const StepOut& so) {
    if (!block_drafting()) return RAD_OK;
    if (block_rows_ > 0) {
        const StepPlan& plan = sched_.plan();
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (so.first_row[i] < 0) continue;
            const StepSlot& S = slots_host_[e.card];   /* in range: the builder refuses others */
            if (S.acc != so.accepted[i] || S.tok[0] != so.token[i]) {
                RAD_ERR("drafter '%s': the card accepted %d draft(s) ending in token %d for "
                        "sequence %llu and the host %d ending in %d; the query pass ran from the "
                        "card's", drafter_.name, S.acc, S.tok[0], (unsigned long long)e.seq,
                        so.accepted[i], so.token[i]);
                sched_.block_end();
                return RAD_E_STATE;
            }
        }
    }
    sched_.block_end();
    if (block_rows_ <= 0) {
        dflash_diag_pending_.clear();
        return RAD_OK;
    }

    Rank& r0 = *ranks_[0];
    if(block_forest_) {
        if(!forest_readback_ || forest_readback_[0]<0) return RAD_E_STATE;
        block_forest_=forest_readback_[0]==1;
    }
    const int steps = block_steps_;
    draft_out_.assign((size_t)block_rows_ * (size_t)steps, 0);
    for (int i = 0; i < block_rows_; ++i) {
        const StepSlot& S = slots_host_[block_row_[(size_t)i].card];
        for (int j = 0; j < steps; ++j)
            draft_out_[(size_t)i * (size_t)steps + (size_t)j] = S.tok[1 + j];
    }
    for (int i = 0; i < block_rows_; ++i) {
        /* As in finish_serial_drafter: the step issued ahead only carries a request whose answer
         * is fixed (Scheduler::step_next_locked), so this agrees with the count it verifies. */
        if (!r0.sampler.allows_speculation(block_row_[(size_t)i].seq)) continue;
        const uint64_t seq = block_row_[(size_t)i].seq;
        int rc=RAD_OK;
        if (block_forest_) {
            if (!forest_readback_ || forest_readback_[0]!=1) return RAD_E_STATE;
            uint64_t n_out=0; bool live=false;
            if (!sched_.committed_seq(seq,&n_out,&live) || !live) continue;
            // block_end released the snapshot hold: use the committed receipt,
            // not an unlocked Request pointer that cancellation/reap can free.
            const int64_t prefix=slots_host_[block_row_[(size_t)i].card].ctx;
            rc=sched_.set_tree_draft(seq,&draft_out_[(size_t)i*steps],forest_readback_+1,steps,
                                     prefix,n_out);
            if(rc==RAD_E_NOTFOUND || (rc==RAD_E_STATE && !sched_.running(seq)))continue;
            if(rc<0)return rc;
            for(auto& rk:ranks_) {
                const int clear=rk->sampler.set_dflash_couple(seq,nullptr,0);
                if(clear<0 && clear!=RAD_E_NOTFOUND)return clear;
            }
        } else rc=sched_.set_draft(seq,&draft_out_[(size_t)i*steps],steps);
        if (dflash_couple_ && !block_forest_) {
            MtpCoupleBindPoint bp;
            bp.found = sched_.committed_seq(seq, &bp.n_out, &bp.live);
            RadDflashCoupleState bound[RAD_MTP_COUPLE_MAX_ROUNDS]{};
            int n_bound = 0, malformed = 0;
            std::string why;
            const int bs = mtp_couple_bind_rounds(bp, dflash_draw_stage_[i].draw,
                &dflash_readback_[i], (int)dflash_couple_rows_, steps,
                slots_host_[block_row_[(size_t)i].card], meta_.n_vocab, bound,
                &n_bound, &why, &malformed);
            if (bs < 0 || malformed) {
                RAD_ERR("DFlash2 coupling refused: %s (%d malformed states)", why.c_str(), malformed);
                return RAD_E_STATE;
            }
            for (auto& rk : ranks_) {
                const int st = rk->sampler.set_dflash_couple(seq, bound, rc == RAD_OK ? n_bound : 0);
                if (st < 0 && st != RAD_E_NOTFOUND) return st;
            }
        }
        auto it = dflash_diag_next_.find(block_row_[(size_t)i].seq);
        if (it != dflash_diag_next_.end())
            it->second.proposal.assign(draft_out_.begin() + (size_t)i * steps,
                                       draft_out_.begin() + (size_t)(i + 1) * steps);
    }
    dflash_diag_pending_ = std::move(dflash_diag_next_);
    return RAD_OK;
}

}  /* namespace rad */
