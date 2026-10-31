#pragma once
#include "rad_abi.h"
#include "rad_spechub.h"
#include "../plugin/spechub/spechub.h"

int r4d_rad_dflash_block_select(const RadArgs*,RadStream);
int r4d_dflash_block_verify_single(const RadArgs*,RadStream);
int r4d_dflash_block_verify_masked(const RadArgs*,RadStream,const int32_t*,int64_t);
int r4d_rad_dflash_block_verify(const RadArgs*,RadStream);
int r4d_shape_dflash_block_verify(const RadParam*,int,int,RadOpdDesc*);
