#define _GNU_SOURCE
#include <link.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

/* Optional, separately compiled compatibility layer. Ordinary identity builds
 * have no launch interception. See launch_compat_audit.c for its exact scope. */
#ifndef MC_EXTRA_REPLACE
#define MC_EXTRA_REPLACE(symbol, address) (address)
#endif

/* Diagnostic ONLY: override reported identity, never execution or memory APIs.
 * This does not make an AMD GPU implement Blackwell instructions. The original
 * ELF is unchanged, but the process no longer has truthful hardware queries. */
typedef int (*get_name_t)(char *, int, int);
typedef int (*get_attr_t)(int *, int, int);
typedef int (*get_cc_t)(int *, int *, int);
typedef int (*get_proc_t)(const char *, void **, int, uint64_t);
typedef int (*get_proc_v2_t)(const char *, void **, int, uint64_t, int *);
static get_name_t original_name;
static get_attr_t original_attr;
static get_cc_t original_cc;
static get_proc_t original_proc;
static get_proc_v2_t original_proc_v2;

static int name(char *p, int n, int d) {
    int rc = original_name(p, n, d);
    if (!rc && n > 0) {
        const char identity[] = "NVIDIA GeForce RTX 5090 [identity diagnostic]";
        size_t count = sizeof(identity) < (size_t)n ? sizeof(identity) : (size_t)n;
        memcpy(p, identity, count);
        p[n - 1] = 0;
    }
    return rc;
}
static int attr(int *p, int a, int d) {
    int rc = original_attr(p, a, d);
    if (!rc) {
        if (a == 75) *p = 12; /* COMPUTE_CAPABILITY_MAJOR */
        if (a == 76) *p = 0;  /* COMPUTE_CAPABILITY_MINOR */
        if (a == 16) *p = 170; /* MULTIPROCESSOR_COUNT: original guard requires 170 */
    }
    return rc;
}
static int cc(int *major, int *minor, int dev) {
    int rc = original_cc(major, minor, dev);
    if (!rc) { *major = 12; *minor = 0; }
    return rc;
}
static uintptr_t replace(const char *symbol, uintptr_t address);
static uintptr_t replace_proc(const char *symbol,uintptr_t address,uint64_t flags) {
    /* The query keeps the unsuffixed name even when it requests per-thread
     * stream semantics. Give separately wrapped exports separate originals. */
    if (flags==2 && !strcmp(symbol,"cuLaunchKernel"))
        return replace("cuLaunchKernel_ptsz",address);
    if (flags==2 && !strcmp(symbol,"cuLaunchKernelEx"))
        return replace("cuLaunchKernelEx_ptsz",address);
    return replace(symbol,address);
}
static uintptr_t replace_versioned_proc(const char *symbol,uintptr_t address,int version,uint64_t flags) {
    /* The unsuffixed legacy export has a different structure ABI. Only the
     * version3020+ proc query denotes the modern CUDA_MEMCPY2D layout. */
    if (!strcmp(symbol,"cuMemcpy2DAsync")) {
        if(version<3020 || (flags!=0 && flags!=2))return address;
        return replace(flags==2?"cuMemcpy2DAsync_v2_ptsz":"cuMemcpy2DAsync_v2",address);
    }
    return replace_proc(symbol,address,flags);
}
static int proc(const char *s, void **p, int v, uint64_t f) {
    int rc = original_proc(s, p, v, f);
    if (!rc && *p) *p = (void *)replace_versioned_proc(s, (uintptr_t)*p,v,f);
    return rc;
}
static int proc_v2(const char *s, void **p, int v, uint64_t f, int *status) {
    int rc = original_proc_v2(s, p, v, f, status);
    if (!rc && *p) *p = (void *)replace_versioned_proc(s, (uintptr_t)*p,v,f);
    return rc;
}
static uintptr_t replace(const char *s, uintptr_t address) {
    if (!strcmp(s, "cuDeviceGetName")) {
        original_name = (get_name_t)address; return (uintptr_t)name;
    }
    if (!strcmp(s, "cuDeviceGetAttribute")) {
        original_attr = (get_attr_t)address; return (uintptr_t)attr;
    }
    if (!strcmp(s, "cuDeviceComputeCapability")) {
        original_cc = (get_cc_t)address; return (uintptr_t)cc;
    }
    if (!strcmp(s, "cuGetProcAddress")) {
        original_proc = (get_proc_t)address; return (uintptr_t)proc;
    }
    if (!strcmp(s, "cuGetProcAddress_v2")) {
        original_proc_v2 = (get_proc_v2_t)address; return (uintptr_t)proc_v2;
    }
    return MC_EXTRA_REPLACE(s, address);
}
unsigned int la_version(unsigned int v) { (void)v; return LAV_CURRENT; }
unsigned int la_objopen(struct link_map *map, Lmid_t id, uintptr_t *cookie) {
    (void)map; (void)id; (void)cookie;
    return LA_FLG_BINDTO | LA_FLG_BINDFROM;
}
uintptr_t la_symbind64(Elf64_Sym *sym, unsigned int index,
                     uintptr_t *ref, uintptr_t *def, unsigned int *flags,
                     const char *symbol) {
    (void)index; (void)ref; (void)def; (void)flags;
    return replace(symbol, sym->st_value);
}
