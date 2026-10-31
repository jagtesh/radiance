#pragma once
#include "rad_abi.h"
#include "rad_spechub.h"
#include "spechub.h"

struct McSelectorCall {
    const int32_t* ids;
    const float* unary;
    const uint16_t* hp;
    const int32_t* anchors;
    const uint16_t *pred,*succ;
    int32_t* out;
    const uint32_t* draws;
    uint32_t* states;
    int M,steps,V,cand_ld,hp_ld,anchor_stride,out_ld,draw_ld,state_round_ld,state_row_ld;
};
int mcproto_select_launch(const RadArgs*,RadStream);
int mcproto_verify_launch(const RadArgs*,RadStream);
int mcproto_verify_masked_launch(const RadArgs*,RadStream,const int32_t*,int64_t);
int mcproto_block_launch(const RadArgs*,RadStream);
int mcproto_block_shape(const RadParam*,int,int,RadOpdDesc*);
