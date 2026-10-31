#pragma once
#include <cstdint>
namespace rad {
/* Eight-node greedy experimental tree: anchor, six primary children, and a
 * second child of node five. Conditional logits use the recovered lattice law.
 * Scratch holds seven complete 16x16 planes, not host-reconstructed scores. */
struct ForestProposalArgs {
    const int32_t* ids = nullptr;
    const float* unary = nullptr;
    const void* hp = nullptr;
    const int32_t* anchor = nullptr;
    const uint16_t* pred = nullptr;
    const uint16_t* succ = nullptr;
    float* lattice = nullptr;
    int32_t* status = nullptr;
    int32_t* output = nullptr;
    int32_t* parents = nullptr;
    int vocab = 0, cand_ld = 0, hp_ld = 256, hp_f32 = 0;
};
}
extern "C" int rad_forest_proposal_launch(const rad::ForestProposalArgs*,void* stream);
