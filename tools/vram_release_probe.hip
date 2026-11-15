// vram_release_probe.hip -- which ways of giving VRAM back leave a stale GPU translation on this card?
// (docs/MEMORY_PRESSURE.md, Stage 5 notes: a decommitted hsa_amd_vmem range still reaches its old pages.)
//
// Each mode: allocate A (n blocks of `blk` bytes), write it from a kernel, give it back the mode's
// way, allocate B (wanting A's pages), write B from a kernel, then write 0x33 through the stale
// pointer A from a kernel and read B. "aliased k/n": k of B's blocks now hold A's write. A stale
// access that faults kills the process (exit by signal): the translation was cleared, which is safe.
//
//   vmem         hsa_amd_vmem: unmap every block, then release every handle; B a fresh vmem range;
//                A remapped
//   vmem_il      unmap + release interleaved block by block (what core/device VMem::decommit did)
//   vmem_il_mapbuf  vmem_il, then the flush of vmem_mapbuf
//   vmem_free    as vmem, plus hsa_amd_vmem_address_free of A's reservation, reserve again at the same
//                address (hint) and map fresh pages there
//   vmem_flush   as vmem, then try to force a flush: recreate the stream and hipMalloc/hipFree an
//                unrelated buffer before B is used
//   vmem_stream  as vmem, then only recreate the stream (a new hardware queue)
//   vmem_malloc  as vmem, then only hipMalloc + hipMemset + hipFree an unrelated 64 MiB buffer
//   vmem_sync    as vmem, then only hipDeviceSynchronize
//   vmem_mapbuf  as vmem, then hsa_amd_memory_pool_allocate + allow_access + free of an unrelated buffer
//   vmem_mapbuf_pre  the same flush (a fresh buffer allocated, mapped, freed) between the unmaps and
//                the handle releases, so the pages go back only after the flush. (Re-granting access
//                to a kept buffer does not flush: 11/64 aliased.)
//   half[_alt][_il][_flush]  the engine's case: give back half of A (its upper half, or every other
//                block with _alt) while the rest stays mapped; _il releases each handle right after its
//                unmap, else all unmaps first; _flush adds the vmem_mapbuf flush before the releases
//   flushcost    the time of one flush_by_map
//   pool         hsa_amd_memory_pool_allocate / hsa_amd_memory_pool_free
//   hip          hipMalloc / hipFree
//
// Build: hipcc -O2 -I/opt/rocm/core-10.0/include tools/vram_release_probe.hip -lhsa-runtime64 -o /tmp/vram_release_probe
// Run:   /tmp/vram_release_probe MODE [blocks] [block_mib] [rounds]
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>

#define HK(x) do { hipError_t _e = (x); if (_e != hipSuccess) { printf("%s -> %s\n", #x, hipGetErrorString(_e)); exit(2); } } while (0)
#define SK(x) do { hsa_status_t _s = (x); if (_s != HSA_STATUS_SUCCESS) { const char* m; hsa_status_string(_s, &m); printf("%s -> %s\n", #x, m); exit(2); } } while (0)

__global__ void kfill(unsigned* p, size_t stride_words, int n, unsigned v) {
    // every block of the range: its first 4 KiB
    for (int b = blockIdx.x; b < n; b += gridDim.x)
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) p[(size_t)b * stride_words + i] = v;
}
__global__ void kpeek(const unsigned* p, size_t stride_words, int n, unsigned* out) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < n; b += gridDim.x * blockDim.x) out[b] = p[(size_t)b * stride_words];
}

static hsa_agent_t gpu{};
static hsa_amd_memory_pool_t vram{};
static hsa_status_t pools(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    uint32_t fl = 0; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram.handle) vram = p;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) { gpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, nullptr); }
    return HSA_STATUS_SUCCESS;
}

static int n = 64;
static size_t blk = 2u << 20;
static hipStream_t st;
static unsigned* out;

static void fill(void* p, unsigned v) { kfill<<<64, 256, 0, st>>>((unsigned*)p, blk / 4, n, v); HK(hipStreamSynchronize(st)); }
static int peek(void* p, unsigned v) {
    kpeek<<<1, 256, 0, st>>>((const unsigned*)p, blk / 4, n, out); HK(hipStreamSynchronize(st));
    int c = 0; for (int i = 0; i < n; ++i) c += out[i] == v; return c;
}

struct VRange { void* va = nullptr; std::vector<hsa_amd_vmem_alloc_handle_t> h; };
static void vmap(VRange& r) {
    hsa_amd_memory_access_desc_t acc{HSA_ACCESS_PERMISSION_RW, gpu};
    r.h.resize(n);
    for (int b = 0; b < n; ++b) {
        char* va = (char*)r.va + b * blk;
        SK(hsa_amd_vmem_handle_create(vram, blk, MEMORY_TYPE_NONE, 0, &r.h[b]));
        SK(hsa_amd_vmem_map(va, blk, 0, r.h[b], 0));
        SK(hsa_amd_vmem_set_access(va, blk, &acc, 1));
    }
}
static bool g_pre = false;
/* A fresh small ordinary allocation, mapped and freed: freeing an ordinary buffer flushes (its
 * stale pointers fault), and the flush takes the vmem range's stale translations with it. */
static void flush_by_map() {
    void* t = nullptr;
    SK(hsa_amd_memory_pool_allocate(vram, 2 << 20, 0, &t));
    SK(hsa_amd_agents_allow_access(1, &gpu, nullptr, t));
    SK(hsa_amd_memory_pool_free(t));
}
static bool g_interleave = false;
static void vunmap(VRange& r) {
    if (g_interleave) {   /* unmap and release block by block, as the engine's VMem did */
        for (int b = 0; b < n; ++b) { SK(hsa_amd_vmem_unmap((char*)r.va + b * blk, blk)); SK(hsa_amd_vmem_handle_release(r.h[b])); }
        r.h.clear();
        return;
    }
    for (int b = 0; b < n; ++b) SK(hsa_amd_vmem_unmap((char*)r.va + b * blk, blk));
    if (g_pre) flush_by_map();
    for (int b = 0; b < n; ++b) SK(hsa_amd_vmem_handle_release(r.h[b]));
    r.h.clear();
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: %s vmem|vmem_free|vmem_flush|pool|hip [blocks] [block_mib] [rounds]\n", argv[0]); return 1; }
    const std::string mode = argv[1];
    if (argc > 2) n = atoi(argv[2]);
    if (argc > 3) blk = (size_t)atoi(argv[3]) << 20;
    const int rounds = argc > 4 ? atoi(argv[4]) : 3;
    g_pre = mode == "vmem_mapbuf_pre";
    g_interleave = mode == "vmem_il" || mode == "vmem_il_mapbuf";
    std::string m2 = mode == "vmem_il" ? "vmem" : mode == "vmem_il_mapbuf" ? "vmem_mapbuf" : mode;
    HK(hipSetDevice(0));
    HK(hipStreamCreate(&st));
    HK(hipHostMalloc((void**)&out, n * sizeof(unsigned), hipHostMallocMapped));
    SK(hsa_init());
    hsa_iterate_agents(agents, nullptr);
    const size_t bytes = blk * n;
    if (mode == "flushcost") {   /* what one flush (allocate, map, free 2 MiB) costs */
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) flush_by_map();
        printf("flush_by_map: %.3f ms each\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 200);
        return 0;
    }
    int worst = 0;
    for (int round = 0; round < rounds; ++round) {
        void* a = nullptr; void* b = nullptr;
        VRange ra, rb;
        if (mode.rfind("half", 0) == 0) {
            /* The engine's case: decommit part of a range while its neighbours stay mapped. A's
             * upper half (every other block with half_alt) goes back; B takes n/2 blocks. */
            const bool alt = mode.find("_alt") != std::string::npos;
            const bool flush = mode.find("_flush") != std::string::npos;
            const bool il = mode.find("_il") != std::string::npos;
            SK(hsa_amd_vmem_address_reserve(&ra.va, bytes, 0, 0));
            const int nb = n / 2;
            SK(hsa_amd_vmem_address_reserve(&rb.va, blk * nb, 0, 0));
            vmap(ra); a = ra.va;
            fill(a, 0x11111111u); (void)peek(a, 0x11111111u);
            std::vector<int> gone;
            for (int i = 0; i < n; ++i) if (alt ? (i & 1) : i >= n - nb) gone.push_back(i);
            for (int i : gone) { SK(hsa_amd_vmem_unmap((char*)a + i * blk, blk)); if (il) SK(hsa_amd_vmem_handle_release(ra.h[i])); }
            if (flush) flush_by_map();
            if (!il) for (int i : gone) SK(hsa_amd_vmem_handle_release(ra.h[i]));
            hsa_amd_memory_access_desc_t acc{HSA_ACCESS_PERMISSION_RW, gpu};
            rb.h.resize(nb);
            for (int j = 0; j < nb; ++j) {
                char* va = (char*)rb.va + j * blk;
                SK(hsa_amd_vmem_handle_create(vram, blk, MEMORY_TYPE_NONE, 0, &rb.h[j]));
                SK(hsa_amd_vmem_map(va, blk, 0, rb.h[j], 0)); SK(hsa_amd_vmem_set_access(va, blk, &acc, 1));
            }
            b = rb.va;
            kfill<<<64, 256, 0, st>>>((unsigned*)b, blk / 4, nb, 0x22222222u); HK(hipStreamSynchronize(st));
            for (int i : gone) {
                char* va = (char*)a + i * blk;
                SK(hsa_amd_vmem_handle_create(vram, blk, MEMORY_TYPE_NONE, 0, &ra.h[i]));
                SK(hsa_amd_vmem_map(va, blk, 0, ra.h[i], 0)); SK(hsa_amd_vmem_set_access(va, blk, &acc, 1));
            }
            fill(a, 0x33333333u);
            kpeek<<<1, 256, 0, st>>>((const unsigned*)b, blk / 4, nb, out); HK(hipStreamSynchronize(st));
            int alias = 0; for (int j = 0; j < nb; ++j) alias += out[j] == 0x33333333u;
            printf("round %d %s: B holds A's write in %d/%d blocks\n", round, mode.c_str(), alias, nb);
            if (alias > worst) worst = alias;
            vunmap(ra);
            for (int j = 0; j < nb; ++j) { SK(hsa_amd_vmem_unmap((char*)b + j * blk, blk)); SK(hsa_amd_vmem_handle_release(rb.h[j])); }
            SK(hsa_amd_vmem_address_free(ra.va, bytes)); SK(hsa_amd_vmem_address_free(rb.va, blk * nb));
            continue;
        }
        if (mode.rfind("vmem", 0) == 0) {
            SK(hsa_amd_vmem_address_reserve(&ra.va, bytes, 0, 0));
            SK(hsa_amd_vmem_address_reserve(&rb.va, bytes, 0, 0));
            vmap(ra); a = ra.va;
            fill(a, 0x11111111u); (void)peek(a, 0x11111111u);
            vunmap(ra);
            if (mode == "vmem_free") {
                void* hint = ra.va;
                SK(hsa_amd_vmem_address_free(ra.va, bytes));
                void* again = nullptr;
                SK(hsa_amd_vmem_address_reserve(&again, bytes, (uint64_t)hint, 0));
                if (again != hint) printf("round %d: the reservation came back at %p, not %p\n", round, again, hint);
                ra.va = again;
            }
            if (mode == "vmem_flush" || mode == "vmem_stream") { HK(hipStreamDestroy(st)); HK(hipStreamCreate(&st)); }
            if (mode == "vmem_flush" || mode == "vmem_malloc") {
                void* tmp = nullptr; HK(hipMalloc(&tmp, 64 << 20)); HK(hipMemset(tmp, 0, 64 << 20)); HK(hipDeviceSynchronize()); HK(hipFree(tmp));
            }
            if (mode == "vmem_sync") HK(hipDeviceSynchronize());
            if (m2 == "vmem_mapbuf") flush_by_map();
            vmap(rb); b = rb.va;
            fill(b, 0x22222222u);
            vmap(ra); a = ra.va;              /* A's pages are new; its VA the same (or the hint's) */
            fill(a, 0x33333333u);
            const int alias = peek(b, 0x33333333u), own = peek(b, 0x22222222u);
            printf("round %d %s: A %p B %p: B holds A's write in %d/%d blocks, its own in %d\n", round, mode.c_str(), a, b, alias, n, own);
            if (alias > worst) worst = alias;
            vunmap(ra); vunmap(rb);
            SK(hsa_amd_vmem_address_free(ra.va, bytes)); SK(hsa_amd_vmem_address_free(rb.va, bytes));
        } else {
            // Ordinary allocations, one per block so freed pages are reused block by block.
            std::vector<void*> av(n), bv(n);
            for (int i = 0; i < n; ++i) {
                if (mode == "pool") SK(hsa_amd_memory_pool_allocate(vram, blk, 0, &av[i]));
                else HK(hipMalloc(&av[i], blk));
                if (mode == "pool") SK(hsa_amd_agents_allow_access(1, &gpu, nullptr, av[i]));
            }
            // A stale pointer table: one kernel writes through each freed pointer below.
            for (int i = 0; i < n; ++i) { kfill<<<1, 256, 0, st>>>((unsigned*)av[i], 0, 1, 0x11111111u); }
            HK(hipStreamSynchronize(st));
            for (int i = 0; i < n; ++i) { if (mode == "pool") SK(hsa_amd_memory_pool_free(av[i])); else HK(hipFree(av[i])); }
            usleep(20000);
            /* Hold A's addresses (VA only) so B gets new addresses, and with luck A's pages. */
            std::vector<void*> hold;
            for (int i = 0; i < n; ++i) {
                void* h = nullptr;
                if (hsa_amd_vmem_address_reserve(&h, blk, (uint64_t)av[i], 0) == HSA_STATUS_SUCCESS) {
                    if (h == av[i]) hold.push_back(h); else hsa_amd_vmem_address_free(h, blk);
                }
            }
            if (round == 0) printf("%zu of A's %d addresses held\n", hold.size(), n);
            int same_va = 0;
            for (int i = 0; i < n; ++i) {
                if (mode == "pool") { SK(hsa_amd_memory_pool_allocate(vram, blk, 0, &bv[i])); SK(hsa_amd_agents_allow_access(1, &gpu, nullptr, bv[i])); }
                else HK(hipMalloc(&bv[i], blk));
                for (int j = 0; j < n; ++j) same_va += bv[i] == av[j];
                kfill<<<1, 256, 0, st>>>((unsigned*)bv[i], 0, 1, 0x22222222u);
            }
            HK(hipStreamSynchronize(st));
            if (same_va) {
                printf("round %d %s: %d of B's blocks came back at one of A's addresses (a stale pointer is then legitimately B)\n", round, mode.c_str(), same_va);
            }
            // Write through the stale pointers that are not B's addresses, then read every B block.
            for (int i = 0; i < n; ++i) {
                bool reused = false; for (int j = 0; j < n; ++j) reused = reused || av[i] == bv[j];
                if (!reused) kfill<<<1, 256, 0, st>>>((unsigned*)av[i], 0, 1, 0x33333333u);
            }
            HK(hipStreamSynchronize(st));
            int alias = 0;
            for (int i = 0; i < n; ++i) { kpeek<<<1, 1, 0, st>>>((const unsigned*)bv[i], 0, 1, out + i); }
            HK(hipStreamSynchronize(st));
            for (int i = 0; i < n; ++i) alias += out[i] == 0x33333333u;
            printf("round %d %s: B holds a stale A write in %d/%d blocks (%d at reused addresses)\n", round, mode.c_str(), alias, n, same_va);
            if (alias > worst) worst = alias;
            for (int i = 0; i < n; ++i) { if (mode == "pool") SK(hsa_amd_memory_pool_free(bv[i])); else HK(hipFree(bv[i])); }
            for (void* h : hold) hsa_amd_vmem_address_free(h, blk);
        }
    }
    printf("RESULT %s worst %d/%d\n", mode.c_str(), worst, n);
    return 0;
}
