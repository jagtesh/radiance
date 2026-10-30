#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace mc138 {
// Partial device-memory view, NOT a recovered author declaration. Observed in
// Qwen38 selector_walk_kernel, recovered ptx-010.ptx. Its argument 7 is indexed
// by blockIdx.x * 24. It loads f32 at +0/+4, u64 at +8 and u32 at +16.
// Bytes +20..23 are unobserved: they may be padding OR another field.
// Original field names, full invariants and host object layouts remain unknown.
struct alignas(8) Qwen38WalkParamsObserved {
    float scalar_0;
    float scalar_4;
    std::uint64_t word_8;
    std::uint32_t word_16;
    std::array<std::byte,4> unobserved_20;
};
static_assert(sizeof(Qwen38WalkParamsObserved)==24);
static_assert(offsetof(Qwen38WalkParamsObserved,scalar_4)==4);
static_assert(offsetof(Qwen38WalkParamsObserved,word_8)==8);
static_assert(offsetof(Qwen38WalkParamsObserved,word_16)==16);
}
