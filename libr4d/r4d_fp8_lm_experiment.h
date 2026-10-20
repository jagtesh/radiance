#pragma once
#include "r4d_fp8_lm.h"
#include <cstdlib>
namespace r4d_fp8 {
// Layout identity is a process-lifetime decision: no live weights may change
// interpretation when an environment variable is changed after declaration.
inline bool lm_fp8_align_enabled() {
    static const bool enabled = [] { const char* v=std::getenv("RADIANCE_EXP_FP8_HEAD_ALIGN"); return v && v[0]=='1' && v[1]=='\0'; }();
    return enabled;
}
inline int64_t lm_fp8_row_bytes(int64_t K) {
    return lm_fp8_align_enabled() ? (lm_row_used(K)+127)&~int64_t(127) : lm_row_bytes(K);
}
inline const char* lm_fp8_layout_tag() {
    return lm_fp8_align_enabled() ? "r4d.fp8lm.b128.a128" : "r4d.fp8lm.b128";
}
}
