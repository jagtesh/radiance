// ABI37 uses the unified eight-candidate coupling state for MTP and DFlash2.
#include "rad_test.h"
#include "rad_spechub.h"
#include "../core/sched/mtp_couple_bind.h"

#include <array>
#include <random>

namespace {
RadMtpCoupleState proposal(int predecessor, double u) {
    RadMtpCoupleState s{};
    int32_t ids[8];
    float scores[8];
    for (int i = 0; i < 8; ++i) {
        ids[i] = i;
        scores[i] = (float)(-0.13 * i + (i == (predecessor + 1) % 8 ? .7 : 0));
    }
    CHECK(rad_mtp_couple_build_q(ids, scores, 8, &s));
    s.draw = {123, 0, 7, 0, 1};
    s.status = 1;
    s.round = 1;
    s.x = s.ids[rad_mtp_couple_pick(s, u)];
    return s;
}
}

TEST(dflash_top8_coupling_keeps_the_target_distribution) {
    std::mt19937_64 rng(119);
    std::uniform_real_distribution<double> uniform(0, 1);
    int32_t ids[8];
    float logits[8];
    double p[8], sum = 0;
    for (int i = 0; i < 8; ++i) {
        ids[i] = i;
        logits[i] = (float)(-.09 * ((i * 7) % 8));
        sum += p[i] = std::exp((double)logits[i]);
    }
    for (double& v : p) v /= sum;
    constexpr int trials = 100000;
    int histogram[8]{};
    for (int i = 0; i < trials; ++i) {
        auto s = proposal(i % 8, uniform(rng));
        REQUIRE(rad_mtp_couple_state_valid(s, 8));
        int32_t out = -1;
        REQUIRE(rad_mtp_couple_decide(s, ids, logits, 8, 8,
                                     uniform(rng), uniform(rng), &out));
        REQUIRE(out >= 0 && out < 8);
        ++histogram[out];
    }
    for (int i = 0; i < 8; ++i)
        CHECK(std::abs((double)histogram[i] / trials - p[i]) <
              6 * std::sqrt(p[i] * (1 - p[i]) / trials));
}

TEST(dflash_equal_laws_accept_every_draw_and_zero_target_mass_rejects) {
    int32_t ids[8];
    float scores[8]{};
    RadMtpCoupleState s{};
    for (int i = 0; i < 8; ++i) ids[i] = i;
    REQUIRE(rad_mtp_couple_build_q(ids, scores, 17, &s));
    for (int i = 0; i < 8; ++i) {
        s.x = i;
        int32_t out = -1;
        REQUIRE(rad_mtp_couple_decide(s, ids, scores, 8, 17, .999999, .37, &out));
        CHECK_EQ(out, i);
        const int32_t forced[] = {8};
        const float forced_score[] = {0};
        REQUIRE(rad_mtp_couple_decide(s, forced, forced_score, 1, 17, 0, .37, &out));
        CHECK_EQ(out, 8);
    }
}

TEST(dflash_binding_rejects_stale_state_and_uses_post_commit_positions) {
    auto s = proposal(2, .71);
    s.draw = {123, 38, 7, 1, 1};
    s.round = 1;
    rad::StepSlot slot{};
    slot.tok[1] = s.x;
    rad::MtpCoupleBindPoint bp{true, true, 43};
    RadMtpCoupleState bound[1]{};
    int n = 0;
    std::string why;
    REQUIRE(rad::mtp_couple_bind_rounds(bp, s.draw, &s, 1, 1, slot, 8, bound, &n, &why) == RAD_OK);
    CHECK_EQ(n, 1);
    CHECK_EQ(bound[0].pos, (uint64_t)43);
    CHECK(rad_mtp_couple_binds(bound[0], 7, 123, 43, 0, s.x, 8));
    CHECK(!rad_mtp_couple_binds(bound[0], 7, 123, 44, 0, s.x, 8));
    auto draw = s.draw;
    ++draw.base;
    CHECK(rad::mtp_couple_bind_rounds(bp, draw, &s, 1, 1, slot, 8, bound, &n, &why) == RAD_E_STATE);
    bp.live = false;
    REQUIRE(rad::mtp_couple_bind_rounds(bp, draw, &s, 1, 1, slot, 8, bound, &n, &why) == RAD_OK);
    CHECK_EQ(n, 0);
}

TEST(dflash_df16_binds_every_proposal_and_rejects_a_stale_last_round) {
    constexpr int rounds = 15;
    static_assert(RAD_MTP_COUPLE_MAX_ROUNDS >= rounds);
    constexpr int stride = 2;
    std::array<RadMtpCoupleState, rounds * stride> states{};
    std::array<RadMtpCoupleState, rounds + 1> bound{};
    rad::StepSlot slot{};
    RadMtpCoupleDraw draw{123, 38, 7, 1, 1};
    for (int r = 1; r <= rounds; ++r) {
        auto s = proposal(r % 8, .71);
        s.draw = draw;
        s.round = r;
        states[(r - 1) * stride] = s;
        slot.tok[r] = s.x;
        REQUIRE(rad_mtp_couple_state_valid(s, 8));
    }
    bound.back().status = -991; // guard the output plane's final row
    rad::MtpCoupleBindPoint bp{true, true, 43};
    int n = -1;
    std::string why;
    REQUIRE(rad::mtp_couple_bind_rounds(bp, draw, states.data(), stride, rounds, slot,
                                       8, bound.data(), &n, &why) == RAD_OK);
    CHECK_EQ(n, rounds);
    CHECK_EQ(bound.back().status, -991);
    for (int r = 1; r <= rounds; ++r) {
        CHECK_EQ(bound[r - 1].pos, uint64_t(43 + r - 1));
        CHECK(rad_mtp_couple_binds(bound[r - 1], draw.seq, draw.seed, 43, r - 1,
                                   slot.tok[r], 8));
    }
    ++states[(rounds - 1) * stride].draw.base;
    CHECK(rad::mtp_couple_bind_rounds(bp, draw, states.data(), stride, rounds, slot,
                                     8, bound.data(), &n, &why) == RAD_E_STATE);
    auto invalid = proposal(0, .4);
    invalid.round = RAD_MTP_COUPLE_MAX_ROUNDS + 1;
    CHECK(!rad_mtp_couple_state_valid(invalid, 8));
}

/* Full blocks are proposed before verification. Each proposal law depends on its selected
 * predecessor; only an accepted prefix may contribute subsequent target rows. */
TEST(dflash_conditional_blocks_preserve_a_markov_target_sequence_law) {
    std::mt19937_64 rng(9811);
    std::uniform_real_distribution<double> uniform(0, 1);
    constexpr int trials = 100000, vocab = 3, length = 3;
    int hist[27]{};
    double P[vocab][vocab];
    for (int prev = 0; prev < vocab; ++prev) {
        double sum = 0;
        for (int i = 0; i < vocab; ++i) sum += P[prev][i] = std::exp(-.3 * ((prev + i) % vocab));
        for (double& v : P[prev]) v /= sum;
    }
    for (int trial = 0; trial < trials; ++trial) {
        int prev = 0, emitted = 0, key = 0;
        while (emitted < length) {
            RadMtpCoupleState states[3]{};
            int dp = prev;
            for (auto& s : states) {
                int32_t ids[8]; float scores[8];
                for (int i = 0; i < 8; ++i) {
                    ids[i] = i < vocab ? i : -1;
                    scores[i] = i < vocab ? (float)(-.6 * ((dp * 2 + i) % vocab)) : -INFINITY;
                }
                REQUIRE(rad_mtp_couple_build_q(ids, scores, vocab, &s));
                dp = s.x = s.ids[rad_mtp_couple_pick(s, uniform(rng))];
            }
            for (auto& s : states) {
                int32_t ids[vocab]; float scores[vocab];
                for (int i = 0; i < vocab; ++i) {
                    ids[i] = i; scores[i] = (float)(-.3 * ((prev + i) % vocab));
                }
                int32_t out = -1;
                REQUIRE(rad_mtp_couple_decide(s, ids, scores, vocab, vocab,
                                             uniform(rng), uniform(rng), &out));
                key = key * vocab + out;
                prev = out;
                if (++emitted == length || out != s.x) break;
            }
        }
        ++hist[key];
    }
    for (int a = 0; a < vocab; ++a)
        for (int b = 0; b < vocab; ++b)
            for (int c = 0; c < vocab; ++c) {
                const double p = P[0][a] * P[a][b] * P[b][c];
                CHECK(std::abs((double)hist[a * 9 + b * 3 + c] / trials - p) <
                      6 * std::sqrt(p * (1 - p) / trials));
            }
}

RAD_TEST_MAIN()
