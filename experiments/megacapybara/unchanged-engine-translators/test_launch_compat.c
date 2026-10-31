#define _GNU_SOURCE
#include <assert.h>
#include "launch_compat_audit.c"
static CUlaunchConfig observed;
static CUlaunchAttribute observed_attrs[32];
static unsigned calls;
static CUresult result_code;
static CUresult CUDAAPI real_launch(const CUlaunchConfig *cfg, CUfunction fn,
                                    void **params, void **extra) {
    assert(fn == (CUfunction)(uintptr_t)0x1234);
    assert(params == (void **)(uintptr_t)0x2345);
    assert(extra == (void **)(uintptr_t)0x3456);
    ++calls;
    if (cfg) {
        observed = *cfg;
        if (cfg->attrs && cfg->numAttrs <= 32)
            memcpy(observed_attrs, cfg->attrs, cfg->numAttrs * sizeof(*cfg->attrs));
    }
    return result_code;
}
static CUresult CUDAAPI real_plain(CUfunction fn, unsigned gx, unsigned gy, unsigned gz,
                                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                   CUstream stream, void **params, void **extra) {
    CUlaunchConfig cfg = {gx,gy,gz,bx,by,bz,shared,stream,NULL,0};
    return real_launch(&cfg,fn,params,extra);
}
int main(void) {
    original_launch_ex = real_launch;
    original_launch_plain = real_plain;
    CUlaunchAttribute attrs[3] = {0};
    attrs[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attrs[0].value.programmaticStreamSerializationAllowed = 1;
    attrs[1].id = CU_LAUNCH_ATTRIBUTE_PRIORITY;
    attrs[1].value.priority = 7;
    attrs[2].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    CUlaunchAttribute snapshot[3]; memcpy(snapshot, attrs, sizeof(attrs));
    CUlaunchConfig cfg = {11, 12, 13, 14, 15, 16, 17, (CUstream)(uintptr_t)0x4567, attrs, 3};
    CUlaunchConfig before = cfg;
    result_code = CUDA_ERROR_NOT_SUPPORTED;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(calls == 1 && observed.numAttrs == 1);
    assert(observed_attrs[0].id == attrs[1].id && observed_attrs[0].value.priority == 7);
    assert(observed.hStream == cfg.hStream && observed.sharedMemBytes == 17);
    assert(observed.gridDimX == 11 && observed.blockDimZ == 16);
    assert(!memcmp(&cfg, &before, sizeof(cfg)) && !memcmp(attrs, snapshot, sizeof(attrs)));
    cfg.numAttrs = 1; result_code = CUDA_ERROR_INVALID_HANDLE;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(observed.numAttrs == 0 && observed.attrs == NULL);
    cfg.attrs = &attrs[1]; cfg.numAttrs = 1;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(observed.attrs == cfg.attrs && observed.numAttrs == 1);
    cfg.numAttrs = 33;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(observed.numAttrs == 33);
    assert(launch_ex(NULL, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(calls == 5 && atomic_load(&rewritten) == 2 && atomic_load(&removed) == 3);
    assert(atomic_load(&plain_calls) == 1);
    cfg.attrs = attrs; cfg.numAttrs = 1; cfg.hStream = NULL;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(atomic_load(&plain_calls) == 1); /* preserve default-stream API semantics */
    cfg.hStream = CU_STREAM_PER_THREAD;
    assert(launch_ex(&cfg, (CUfunction)(uintptr_t)0x1234,
                     (void **)(uintptr_t)0x2345, (void **)(uintptr_t)0x3456) == result_code);
    assert(atomic_load(&plain_calls) == 1);
    puts("launch compatibility CPU checks passed: preserve inputs/unknown attributes/stream/return codes");
    return 0;
}
