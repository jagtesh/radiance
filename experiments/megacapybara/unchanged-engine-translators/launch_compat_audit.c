/* Build with the official CUDA driver headers, not copied struct guesses.
 * CUDA's PDL flag permits overlap; removing it selects normal same-stream
 * ordering. No other attribute is removed, no synchronization is fabricated,
 * and the real translator's exact launch return code is propagated. */
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <link.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifndef MC_LIBRARY_REPLACE
#define MC_LIBRARY_REPLACE(symbol, address) (address)
#endif

_Static_assert(sizeof(CUlaunchConfig) == 56, "CUDA x86_64 launch config");
_Static_assert(offsetof(CUlaunchConfig, hStream) == 32, "stream offset");
_Static_assert(offsetof(CUlaunchConfig, attrs) == 40, "attributes offset");
_Static_assert(offsetof(CUlaunchConfig, numAttrs) == 48, "count offset");
_Static_assert(sizeof(CUlaunchAttribute) == 72, "attribute stride");
_Static_assert(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION == 6, "PDL ID");

typedef CUresult (CUDAAPI *launch_ex_t)(const CUlaunchConfig *, CUfunction, void **, void **);
typedef CUresult (CUDAAPI *launch_plain_t)(CUfunction, unsigned, unsigned, unsigned,
                                         unsigned, unsigned, unsigned, unsigned,
                                         CUstream, void **, void **);
static launch_ex_t original_launch_ex;
static launch_ex_t original_launch_ex_ptsz;
static launch_plain_t original_launch_plain;
static _Atomic unsigned long long launches, rewritten, removed, failed, plain_calls;

static launch_plain_t plain_launch(void) {
    if (original_launch_plain) return original_launch_plain;
    const char *path = getenv("MC_REAL_CUDA_LIB");
    if (!path || path[0] != '/') return NULL;
    /* Audit modules occupy another linker namespace. Reuse the existing real
     * translator in the base namespace; never initialize a second instance. */
    void *handle = dlmopen(LM_ID_BASE, path, RTLD_NOLOAD | RTLD_NOW);
    if (!handle) return NULL;
    original_launch_plain = (launch_plain_t)dlsym(handle, "cuLaunchKernel");
    return original_launch_plain;
}

static CUresult compat_launch(launch_ex_t original, const CUlaunchConfig *config,
                              CUfunction function, void **params, void **extra) {
    unsigned long long call = atomic_fetch_add(&launches, 1) + 1;
    if (!config || !config->attrs || config->numAttrs > 32)
        return original(config, function, params, extra);
    CUlaunchAttribute attributes[32];
    unsigned kept = 0, dropped = 0;
    for (unsigned i = 0; i < config->numAttrs; ++i) {
        if (config->attrs[i].id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
            ++dropped;
        else attributes[kept++] = config->attrs[i];
    }
    CUlaunchConfig local = *config;
    if (dropped) {
        local.attrs = kept ? attributes : NULL;
        local.numAttrs = kept;
        atomic_fetch_add(&rewritten, 1);
        atomic_fetch_add(&removed, dropped);
    }
    const CUlaunchConfig *selected = dropped ? &local : config;
    CUresult result;
    /* The v7 _ptsz extended entry point is unimplemented. Ordinary launches
     * have identical ordering for explicit streams. Keep every default-stream
     * sentinel and every other attribute on the original extended path. */
    if (selected->numAttrs == 0 && (uintptr_t)selected->hStream > 2) {
        launch_plain_t launch = plain_launch();
        if (launch) {
            atomic_fetch_add(&plain_calls, 1);
            result = launch(function, selected->gridDimX, selected->gridDimY, selected->gridDimZ,
                            selected->blockDimX, selected->blockDimY, selected->blockDimZ,
                            selected->sharedMemBytes, selected->hStream, params, extra);
        } else result = original(selected, function, params, extra);
    } else result = original(selected, function, params, extra);
    if (result != CUDA_SUCCESS) atomic_fetch_add(&failed, 1);
    if (call <= 8) {
        char message[192];
        int n = snprintf(message, sizeof(message),
            "[MC_LAUNCH_COMPAT] call=%llu attrs_before=%u attrs_after=%u removed=%u real_rc=%d\n",
            call, config->numAttrs, dropped ? kept : config->numAttrs, dropped, (int)result);
        if (n > 0) {
            ssize_t written = write(2, message, (size_t)n < sizeof(message) ? (size_t)n : sizeof(message)-1);
            (void)written;
        }
    }
    return result;
}
static CUresult CUDAAPI launch_ex(const CUlaunchConfig *config, CUfunction function,
                                  void **params, void **extra) {
    return compat_launch(original_launch_ex, config, function, params, extra);
}
static CUresult CUDAAPI launch_ex_ptsz(const CUlaunchConfig *config, CUfunction function,
                                       void **params, void **extra) {
    return compat_launch(original_launch_ex_ptsz, config, function, params, extra);
}
static uintptr_t replace_launch(const char *name, uintptr_t address) {
    if (!strcmp(name, "cuLaunchKernelEx")) {
        original_launch_ex = (launch_ex_t)address;
        return (uintptr_t)launch_ex;
    }
    if (!strcmp(name, "cuLaunchKernelEx_ptsz")) {
        original_launch_ex_ptsz = (launch_ex_t)address;
        return (uintptr_t)launch_ex_ptsz;
    }
    return MC_LIBRARY_REPLACE(name, address);
}
#define MC_EXTRA_REPLACE(symbol, address) replace_launch(symbol, address)
#include "identity_audit.c"

__attribute__((destructor)) static void report_launches(void) {
    char message[256];
    int n = snprintf(message, sizeof(message),
        "[MC_LAUNCH_COMPAT] calls=%llu rewritten=%llu PDL_attrs_removed=%llu real_launch_errors=%llu plain_launches=%llu\n",
        atomic_load(&launches), atomic_load(&rewritten),
        atomic_load(&removed), atomic_load(&failed), atomic_load(&plain_calls));
    if (n > 0) {
        ssize_t written = write(2, message, (size_t)n < sizeof(message) ? (size_t)n : sizeof(message)-1);
        (void)written;
    }
}
