// vmem_alias_repro.cpp -- standalone HSA repro: after hsa_amd_vmem_unmap + handle_release of range A, a new handle B (A's old pages) and a new handle remapped at A, writes to A land in B (docs/MEMORY_PRESSURE.md, Stage 5 notes).
// Build: g++ -O1 -I/opt/rocm/core-10.0/include tools/vmem_alias_repro.cpp -L/opt/rocm/core-10.0/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/core-10.0/lib -o /tmp/vmem_alias_repro; run: /tmp/vmem_alias_repro 16 [whole]. Env READ_UNMAPPED=1 reads A while unmapped (SDMA faults: page not present).
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <unistd.h>

static hsa_agent_t gpu{}, cpu{};
static hsa_amd_memory_pool_t vram{}, sys{};
#define CK(x) do { hsa_status_t _s = (x); if (_s != HSA_STATUS_SUCCESS) { const char* m; hsa_status_string(_s, &m); printf("%s -> %s\n", #x, m); return 1; } } while (0)

static hsa_status_t pools(hsa_amd_memory_pool_t p, void* d) {
    hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    uint32_t fl; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (d == &vram && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram.handle) vram = p;
    if (d == &sys && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !sys.handle) sys = p;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) { gpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, &vram); }
    if (t == HSA_DEVICE_TYPE_CPU && !cpu.handle) { cpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, &sys); }
    return HSA_STATUS_SUCCESS;
}
static size_t G; static int n;
static std::vector<hsa_amd_vmem_alloc_handle_t> ha, hb;
static uint8_t* host;
static int copy(void* dst, hsa_agent_t da, const void* src, hsa_agent_t sa, size_t bytes) {
    hsa_signal_t s; hsa_signal_create(1, 0, nullptr, &s);
    hsa_status_t st = hsa_amd_memory_async_copy(dst, da, src, sa, bytes, 0, nullptr, s);
    if (st != HSA_STATUS_SUCCESS) { printf("copy failed %d\n", st); return 1; }
    hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    hsa_signal_destroy(s); return 0;
}
static int commit(char* va, std::vector<hsa_amd_vmem_alloc_handle_t>& h, bool whole) {
    hsa_amd_memory_access_desc_t acc{HSA_ACCESS_PERMISSION_RW, gpu};
    if (whole) { h.resize(1); CK(hsa_amd_vmem_handle_create(vram, G * n, MEMORY_TYPE_NONE, 0, &h[0])); CK(hsa_amd_vmem_map(va, G * n, 0, h[0], 0)); CK(hsa_amd_vmem_set_access(va, G * n, &acc, 1)); return 0; }
    h.resize(n);
    for (int g = 0; g < n; ++g) { CK(hsa_amd_vmem_handle_create(vram, G, MEMORY_TYPE_NONE, 0, &h[g])); CK(hsa_amd_vmem_map(va + g * G, G, 0, h[g], 0)); CK(hsa_amd_vmem_set_access(va + g * G, G, &acc, 1)); }
    return 0;
}
static int decommit(char* va, std::vector<hsa_amd_vmem_alloc_handle_t>& h) {
    if (h.size() == 1) { CK(hsa_amd_vmem_unmap(va, G * n)); CK(hsa_amd_vmem_handle_release(h[0])); return 0; }
    for (int g = 0; g < n; ++g) { CK(hsa_amd_vmem_unmap(va + g * G, G)); CK(hsa_amd_vmem_handle_release(h[g])); }
    return 0;
}
static int fill(char* va, uint8_t v) { memset(host, v, G); for (int g = 0; g < n; ++g) if (copy(va + g * G, gpu, host, cpu, G)) return 1; return 0; }
static int count(char* va, uint8_t v) { int c = 0; for (int g = 0; g < n; ++g) { memset(host, 0, 64); if (copy(host, cpu, va + g * G, gpu, 4096)) return -1; c += host[0] == v; } return c; }
int main(int argc, char** argv) {
    n = argc > 1 ? atoi(argv[1]) : 16;
    const bool whole = argc > 2 && !strcmp(argv[2], "whole");
    CK(hsa_init()); hsa_iterate_agents(agents, nullptr);
    CK(hsa_amd_memory_pool_get_info(vram, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &G));
    printf("granule %zu, %d granules, %s mappings\n", G, n, whole ? "one" : "per-granule");
    CK(hsa_amd_memory_pool_allocate(sys, G, 0, (void**)&host)); CK(hsa_amd_agents_allow_access(1, &gpu, nullptr, host));
    void *a = nullptr, *b = nullptr;
    CK(hsa_amd_vmem_address_reserve(&a, G * n, 0, 0)); CK(hsa_amd_vmem_address_reserve(&b, G * n, 0, 0));
    for (int round = 0; round < 3; ++round) {
        if (commit((char*)a, ha, whole)) return 1;
        if (fill((char*)a, 0x11)) return 1;
        if (decommit((char*)a, ha)) return 1;
        usleep(50000);
        if (commit((char*)b, hb, whole)) return 1;
        if (fill((char*)b, 0x22)) return 1;
        int a22 = getenv("READ_UNMAPPED") ? count((char*)a, 0x22) : -1;
        int b1 = getenv("EXTRA") ? count((char*)b, 0x22) : -1;
        if (getenv("GAP_US")) usleep(atoi(getenv("GAP_US")));
        if (commit((char*)a, ha, whole)) return 1;
        if (getenv("GAP2_US")) usleep(atoi(getenv("GAP2_US")));
        if (getenv("PINFO")) for (int g = 0; g < n; ++g) {
            hsa_amd_pointer_info_t pi{}; pi.size = sizeof pi;
            hsa_amd_pointer_info((char*)a + g * G, &pi, nullptr, nullptr, nullptr);
            if (g == 0) printf("  pointer_info A: type %d agentBase %p hostBase %p size %zu\n", pi.type, pi.agentBaseAddress, pi.hostBaseAddress, pi.sizeInBytes);
        }
        if (getenv("PINFOB")) { hsa_amd_pointer_info_t pi{}; pi.size = sizeof pi; hsa_amd_pointer_info((char*)b, &pi, nullptr, nullptr, nullptr);
            printf("  pointer_info B: type %d agentBase %p hostBase %p size %zu\n", pi.type, pi.agentBaseAddress, pi.hostBaseAddress, pi.sizeInBytes); }
        int b2 = getenv("EXTRA") ? count((char*)b, 0x22) : -1;
        printf("  B after its fill: %d/%d 0x22; after A's recommit (no write yet): %d; handles A %llx B %llx\n", b1, n, b2,
               (unsigned long long)ha[0].handle, (unsigned long long)hb[0].handle);
        if (fill((char*)a, 0x33)) return 1;
        printf("round %d: decommitted A reads B's data in %d/%d; after A's recommit B holds 0x22 in %d, A's 0x33 in %d\n",
               round, a22, n, count((char*)b, 0x22), count((char*)b, 0x33));
        if (decommit((char*)a, ha) || decommit((char*)b, hb)) return 1;
        usleep(50000);
    }
    return 0;
}
