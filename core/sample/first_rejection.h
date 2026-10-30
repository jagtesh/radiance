/* First actual disagreement after the committed prefix. A stop token may have cut the
 * accepted prefix before the disagreement, in which case there is nothing to report. */
#ifndef RAD_SAMPLE_FIRST_REJECTION_H
#define RAD_SAMPLE_FIRST_REJECTION_H

#include <cstdint>
#include <algorithm>

namespace rad {
inline bool first_rejection(const int32_t* draft, const int32_t* target, int n_draft,
                            int committed_accepted) {
    return draft && target && committed_accepted >= 0 && committed_accepted < n_draft &&
           draft[committed_accepted] != target[committed_accepted];
}
/* Reject an inconsistent capture instead of attributing a stale or malformed row. */
inline bool dflash_capture_valid(const int32_t* coarse, const int32_t* reranked,
                                 int32_t selected) {
    if (!coarse || !reranked || std::find(reranked, reranked + 16, selected) == reranked + 16)
        return false;
    int32_t a[32], b[32];
    std::copy(coarse, coarse + 32, a);
    std::copy(reranked, reranked + 32, b);
    std::sort(a, a + 32);
    std::sort(b, b + 32);
    return a[0] >= 0 && std::equal(a, a + 32, b) &&
           std::adjacent_find(a, a + 32) == a + 32;
}
enum class DflashAttribution { invalid, coarse_miss, truncated, selector_miss };
inline DflashAttribution dflash_attribution(const int32_t* coarse, const int32_t* reranked,
                                            int32_t selected, int32_t target) {
    if (!dflash_capture_valid(coarse, reranked, selected) || selected == target)
        return DflashAttribution::invalid;
    if (std::find(coarse, coarse + 32, target) == coarse + 32)
        return DflashAttribution::coarse_miss;
    return std::find(reranked, reranked + 16, target) == reranked + 16
               ? DflashAttribution::truncated : DflashAttribution::selector_miss;
}
}
#endif
