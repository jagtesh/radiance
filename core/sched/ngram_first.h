/* Bounded CPU prompt lookup for the optional block-drafter cascade. No neural weights,
 * allocation or cross-request token history. Confidence is a routing heuristic only;
 * the ordinary target verifier remains authoritative. */
#pragma once
#include <algorithm>
#include <cstdint>

namespace rad {
struct NgramFirst {
    static constexpr int kMatch = 8;
    static constexpr int kMinDraft = 3;
    static constexpr int kScan = 4096;
    static constexpr int kCooldown = 8;
    static constexpr int kProbe = 16;
    double acceptance = 0.8;
    int cooldown = 0;
    /* What the neural drafter has been landing a step on this request (accepted drafts, a running
     * mean), and how many lookups in a row lost to it. A copy is routed to the verifier only when
     * it is expected to land more than the drafter would: a tree drafter that can see the same
     * text lands eleven or more on it, and a copy that breaks at every escaped line end lands
     * fewer. Every kProbe-th losing lookup goes through anyway, so a change in the text is seen. */
    double neural = 3.0;
    int    lost = 0;

    void observe_neural(int accepted) {
        neural = 0.75 * neural + 0.25 * (double)std::max(accepted, 0);
    }

    void observe(int drafted, int accepted) {
        if (drafted <= 0) return;
        acceptance = 0.75 * acceptance + 0.25 *
            (double)std::clamp(accepted, 0, drafted) / drafted;
        if (accepted < kMinDraft || acceptance < 0.6) cooldown = kCooldown;
    }

    /* `at` reads the committed prompt ++ output. A repeated eight-token suffix must have
     * at least three following tokens. Conflicting continuations in the search window
     * shorten the proposal to their common prefix; short/ambiguous matches fall back. */
    template<class At>
    int propose(int64_t n, int depth, At at, int32_t* out) {
        if (cooldown > 0) {
            if (--cooldown == 0) acceptance = 0.8; // allow a probe when the text changes
            return 0;
        }
        if (depth < kMinDraft || n < kMatch + kMinDraft) return 0;
        const int64_t end = n - kMatch;
        const int64_t begin = std::max<int64_t>(0, end - kScan);
        int count = 0;
        for (int64_t j = end - 1; j >= begin; --j) {
            int t = 0;
            while (t < kMatch && at(j + t) == at(end + t)) ++t;
            if (t != kMatch) continue;
            const int d = (int)std::min<int64_t>(depth, n - j - kMatch);
            if (d < kMinDraft) continue;
            if (!count) {
                count = d;
                for (int i = 0; i < count; ++i) out[i] = at(j + kMatch + i);
            } else {
                count = std::min(count, d);
                int i = 0;
                while (i < count && out[i] == at(j + kMatch + i)) ++i;
                count = i;
                if (count < kMinDraft) return 0;
            }
        }
        // A deliberately conservative proxy, not a measured speedup prediction.
        if (count * acceptance < 2.0) return 0;
        if (count * acceptance >= neural) { lost = 0; return count; }
        if (++lost >= kProbe) { lost = 0; return count; }
        return 0;
    }
};
} // namespace rad
