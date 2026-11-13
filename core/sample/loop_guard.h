/* loop_guard.h -- a reply that has fallen into repeating itself.
 *
 * One guard per request, fed every committed token and every speculative round. Three signals,
 * after the detector MegaCapybara 1.38 ships (its thresholds, read from the binary):
 *
 *   ExactRepeat      the reply matches itself `period` tokens back for at least two periods and
 *                    256 tokens in all (512 for a period of 8 or less, which short lists and
 *                    separators produce honestly).
 *   RepeatedGrams    of the 16-grams sampled every 8th token over at least 1024 tokens, three
 *                    quarters were already seen in the last 2048: a loop that is not verbatim.
 *   FullAcceptance   the drafter has been right about nearly everything for 32 rounds while 40%
 *                    of the sampled 16-grams repeat: a drafter is only that good at text it has
 *                    already seen.
 *
 * The guard reports; what to do about it is the sampler's (--loop-guard).
 */
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {

class LoopGuard {
public:
    enum class Signal { None, ExactRepeat, RepeatedGrams, FullAcceptance };
    static const char* name(Signal s) {
        return s == Signal::ExactRepeat ? "exact repeat" : s == Signal::RepeatedGrams ? "repeated n-grams"
             : s == Signal::FullAcceptance ? "sustained full acceptance" : "none";
    }

    static constexpr int kMaxPeriod = 1024, kGram = 16, kGramEvery = 8, kGramWindow = 256;
    static constexpr int kRounds = 32;

    /* `full_round` is the most tokens one round can emit (drafts + 1); a streak counts as full
     * acceptance from half of it, where MegaCapybara asks 7.5 of its 8: DFlash2's fifteen drafts
     * are rarely all kept even inside a loop, and the n-gram test carries the rest. */
    explicit LoopGuard(int full_round = 16) : run_(kMaxPeriod + 1, 0), full_round_(full_round) {}

    void reset() {
        hist_.clear();
        std::fill(run_.begin(), run_.end(), 0);
        grams_.clear();
        seen_.clear();
        repeated_ = 0;
        rounds_.clear();
        round_sum_ = 0;
    }

    size_t size() const { return hist_.size(); }

    /* Whether emitting `token` next would complete a loop. *period is the repeat distance of an
     * exact repeat, 0 otherwise. Call before push(token). */
    Signal check(int32_t token, int* period = nullptr) const {
        if (period) *period = 0;
        const int n = (int)hist_.size();
        const int reach = std::min(n, kMaxPeriod);
        /* `shorter`: how far the periods of 8 or less already explain the tail, so a long period
         * that is only a multiple of a short one is not reported in its place. */
        int shorter = 0;
        for (int d = 1; d <= reach; ++d) {
            if (hist_[(size_t)(n - d)] != token) {
                if (d < 9) shorter = std::max(shorter, d);
                continue;
            }
            const int len = run_[(size_t)d] + 1, span = len + d;
            if (d <= 8) {
                shorter = std::max(shorter, span);
                if (len >= 2 * d && span >= 512) { if (period) *period = d; return Signal::ExactRepeat; }
            } else if (shorter < span && len >= 2 * d && span >= 256) {
                if (period) *period = d;
                return Signal::ExactRepeat;
            }
        }
        if (n < kGram - 1 || ((n + 1) % kGramEvery) != 0) return Signal::None;
        const auto it = grams_.find(gram_hash(token));
        const int  rep = repeated_ + (it != grams_.end() && it->second > 0 ? 1 : 0);
        const int  windows = (int)seen_.size() + 1;
        const double share = (double)rep / (double)windows;
        if (windows * kGramEvery >= 1024 && share >= 0.75) return Signal::RepeatedGrams;
        if ((int)rounds_.size() >= kRounds && round_sum_ >= kRounds * full_round_ / 2 &&
            windows * kGramEvery >= 256 && share >= 0.4)
            return Signal::FullAcceptance;
        return Signal::None;
    }

    /* Share of the sampled 16-grams that repeat, for the log. */
    double repeated_share() const { return seen_.empty() ? 0.0 : (double)repeated_ / (double)seen_.size(); }

    void push(int32_t token) {
        const int n = (int)hist_.size();
        const int reach = std::min(n, kMaxPeriod);
        for (int d = 1; d <= reach; ++d)
            run_[(size_t)d] = hist_[(size_t)(n - d)] == token ? run_[(size_t)d] + 1 : 0;
        if (n >= kGram - 1 && ((n + 1) % kGramEvery) == 0) {
            const uint64_t h = gram_hash(token);
            int& count = grams_[h];
            const bool again = count > 0;
            ++count;
            seen_.emplace_back(h, again);
            repeated_ += again ? 1 : 0;
            while ((int)seen_.size() > kGramWindow) {
                const auto old = seen_.front();
                seen_.pop_front();
                repeated_ -= old.second ? 1 : 0;
                const auto it = grams_.find(old.first);
                if (it != grams_.end() && --it->second == 0) grams_.erase(it);
            }
        }
        hist_.push_back(token);
    }

    /* One speculative round that emitted `tokens`. */
    void round(int tokens) {
        rounds_.push_back(tokens);
        round_sum_ += tokens;
        while ((int)rounds_.size() > kRounds) { round_sum_ -= rounds_.front(); rounds_.pop_front(); }
    }

    /* The last n tokens. */
    std::vector<int32_t> tail(int n) const {
        const size_t take = std::min<size_t>((size_t)std::max(n, 0), hist_.size());
        return std::vector<int32_t>(hist_.end() - (ptrdiff_t)take, hist_.end());
    }

private:
    /* FNV-1a over the last 15 tokens and `token`. */
    uint64_t gram_hash(int32_t token) const {
        uint64_t h = 0xcbf29ce484222325ull;
        const size_t n = hist_.size();
        for (size_t i = n - (kGram - 1); i < n; ++i) h = (h ^ (uint32_t)hist_[i]) * 0x100000001b3ull;
        return (h ^ (uint32_t)token) * 0x100000001b3ull;
    }

    std::vector<int32_t>                   hist_;
    std::vector<int>                       run_;     /* run_[d]: how long the tail has matched itself d back */
    std::unordered_map<uint64_t, int>      grams_;
    std::deque<std::pair<uint64_t, bool>>  seen_;    /* sampled 16-grams, and whether each was a repeat */
    int                                    repeated_ = 0;
    std::deque<int>                        rounds_;
    int                                    round_sum_ = 0;
    int                                    full_round_;
};

}  /* namespace rad */
