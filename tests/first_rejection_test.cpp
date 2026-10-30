#include "../core/sample/first_rejection.h"
#include <cassert>

int main() {
    const int32_t draft[] = { 10, 20, 30 };
    const int32_t target[] = { 10, 21, 31, 40 };
    assert(rad::first_rejection(draft, target, 3, 1));
    assert(!rad::first_rejection(draft, target, 3, 0)); // stop at an accepted token
    assert(!rad::first_rejection(draft, target, 3, 3)); // all accepted
    assert(!rad::first_rejection(draft, target, 3, -1));
    assert(!rad::first_rejection(nullptr, target, 3, 1));
    const int32_t first[] = { 11, 20, 30, 40 };
    assert(rad::first_rejection(draft, first, 3, 0));
    const int32_t last[] = { 10, 20, 31, 40 };
    assert(rad::first_rejection(draft, last, 3, 2));
    int32_t coarse[32], reranked[32];
    for (int i = 0; i < 32; ++i) { coarse[i] = i; reranked[i] = 31 - i; }
    assert(rad::dflash_capture_valid(coarse, reranked, 31));
    using A = rad::DflashAttribution;
    assert(rad::dflash_attribution(coarse, reranked, 31, 100) == A::coarse_miss);
    assert(rad::dflash_attribution(coarse, reranked, 31, 0) == A::truncated);
    assert(rad::dflash_attribution(coarse, reranked, 31, 30) == A::selector_miss);
    assert(rad::dflash_attribution(coarse, reranked, 31, 31) == A::invalid);
    assert(!rad::dflash_capture_valid(coarse, reranked, 0));
    reranked[31] = 31;
    assert(!rad::dflash_capture_valid(coarse, reranked, 31));
}
