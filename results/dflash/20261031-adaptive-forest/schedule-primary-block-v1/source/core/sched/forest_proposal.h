#pragma once
#include <cstdint>
namespace rad {
// Private core wire. Q and sampled siblings stay on device through verification
// and commit. Physical row order is not logical depth or a random coordinate.
struct ForestDevicePacket {
    uint32_t version=2;
    int32_t count=0;
    uint64_t sequence=0,seed=0,draw_base=0;
    int32_t parent[8]{},depth[8]{},token[8]{};
    int32_t ids[8][16]{};
    double q[8][16]{};
    float logits[8][16]{},unary[8][16]{};
    float temperature=1;
};
struct ForestProposalArgs {
    const int32_t* ids=nullptr;
    const float* unary=nullptr;
    const void* hp=nullptr;
    const int32_t* anchor=nullptr;
    const uint16_t* pred=nullptr;
    const uint16_t* succ=nullptr;
    ForestDevicePacket* packet=nullptr;
    int32_t* status=nullptr; // 0 full chain retained; 1 tree; negative malformed
    int32_t* output=nullptr;
    int32_t* parents=nullptr;
    uint64_t sequence=0,seed=0,base=0;
    float temperature=0;
    float branch_threshold=.80f;
    int policy_fork=-1; // committed-history choice; -1 uses bootstrap lookahead
    int vocab=0,cand_ld=0,hp_ld=256,hp_f32=0;
};
struct ForestVerifyArgs {
    const ForestDevicePacket* packet=nullptr;
    const int32_t* ids=nullptr;
    const float* logits=nullptr;
    const int32_t* eos=nullptr;
    int32_t* output=nullptr;
    int32_t* accepted=nullptr;
    int32_t* selected=nullptr;
    int32_t* status=nullptr;
    uint64_t sequence=0,seed=0,base=0,draw_base=0;
    int width=0,rows=0,n_eos=0,cap=8,vocab=0;
    bool calibrate=false; // status always has nine words; [1:3] are lagged policy feedback
};
}
extern "C" int rad_forest_proposal_launch(const rad::ForestProposalArgs*,void* stream);
extern "C" int rad_forest_verify_launch(const rad::ForestVerifyArgs*,void* stream);
