// Does hsa_amd_vmem_map honour in_offset? One 8 MiB block, 4 slices of 2 MiB mapped by offset
// (through an imported handle, and through the owner's own), a distinct pattern copied into each,
// read back through a whole mapping of the owner's handle.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static hsa_agent_t gpu{}, cpu{}; static hsa_amd_memory_pool_t vram{};
static hsa_status_t pools(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg; uint32_t fl = 0;
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !vram.handle) vram = p;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) { gpu = a; hsa_amd_agent_iterate_memory_pools(a, pools, nullptr); }
    if (t == HSA_DEVICE_TYPE_CPU && !cpu.handle) cpu = a;
    return HSA_STATUS_SUCCESS;
}
#define SK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { fprintf(stderr, "%s -> 0x%x\n", #x, (unsigned)s_); exit(9); } } while (0)
static void copy(void* dst, hsa_agent_t da, const void* src, hsa_agent_t sa, size_t n) {
    hsa_signal_t sig; SK(hsa_signal_create(1, 0, nullptr, &sig));
    SK(hsa_amd_memory_async_copy(dst, da, src, sa, n, 0, nullptr, sig));
    hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
    hsa_signal_destroy(sig);
}
int main(int argc, char** argv) {
    const bool imported = argc > 1 && !strcmp(argv[1], "imported");
    const size_t G = 2u << 20, N = 4;
    SK(hsa_init()); hsa_iterate_agents(agents, nullptr);
    hsa_amd_vmem_alloc_handle_t own, h; SK(hsa_amd_vmem_handle_create(vram, N * G, MEMORY_TYPE_NONE, 0, &own));
    h = own;
    if (imported) { int fd; SK(hsa_amd_vmem_export_shareable_handle(&fd, own, 0)); SK(hsa_amd_vmem_import_shareable_handle(fd, &h)); close(fd); }
    hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
    void* whole = nullptr; SK(hsa_amd_vmem_address_reserve(&whole, N * G, 0, 0));
    void* sl = nullptr; SK(hsa_amd_vmem_address_reserve(&sl, N * G, 0, 0));
    uint8_t* host = (uint8_t*)aligned_alloc(4096, N * G); void* hl = nullptr; SK(hsa_amd_memory_lock(host, N * G, &gpu, 1, &hl));
    // Zero the block through a whole mapping of the owner's handle.
    SK(hsa_amd_vmem_map(whole, N * G, 0, own, 0)); SK(hsa_amd_vmem_set_access(whole, N * G, &acc, 1));
    memset(host, 0, N * G); copy(whole, gpu, hl, cpu, N * G);
    for (size_t k = 0; k < N; ++k) { SK(hsa_amd_vmem_map((char*)sl + k * G, G, k * G, h, 0)); SK(hsa_amd_vmem_set_access((char*)sl + k * G, G, &acc, 1)); }
    for (size_t k = 0; k < N; ++k) { memset(host, 0x10 + (int)k, G); copy((char*)sl + k * G, gpu, hl, cpu, G); }
    memset(host, 0xee, N * G); copy(hl, cpu, whole, gpu, N * G);
    printf("%s handle, slices mapped by offset; the block read whole:", imported ? "imported" : "own");
    for (size_t k = 0; k < N; ++k) printf("  granule %zu: first %02x last %02x (want %02x)", k, host[k * G], host[k * G + G - 1], 0x10 + (int)k);
    printf("\n");
    return 0;
}
