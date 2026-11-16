// Plain HSA (no HIP, no kernels): what limits a process importing many VRAM blocks.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sys/resource.h>
#include <dirent.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <vector>
static hsa_agent_t gpu{}; static hsa_amd_memory_pool_t vram{};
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
    return HSA_STATUS_SUCCESS;
}
static int nfds() { int n = 0; DIR* d = opendir("/proc/self/fd"); while (readdir(d)) ++n; closedir(d); return n - 3; }
static const char* S(hsa_status_t s) { const char* m = "?"; hsa_status_string(s, &m); static char b[64]; snprintf(b, sizeof b, "0x%x", (unsigned)s); return s == HSA_STATUS_SUCCESS ? "OK" : b; }
int main(int argc, char** argv) {
    const char* t = argc > 1 ? argv[1] : "limit";
    const size_t G = 2u << 20;
    if (hsa_init() != HSA_STATUS_SUCCESS) return 2;
    hsa_iterate_agents(agents, nullptr);
    if (!vram.handle) return 3;
    if (!strcmp(t, "limit")) {            // soft nofile = now + 20: how many imports?
        const int N = 40;
        std::vector<hsa_amd_vmem_alloc_handle_t> own(N), imp(N);
        std::vector<int> fd(N);
        for (int i = 0; i < N; ++i) { if (hsa_amd_vmem_handle_create(vram, G, MEMORY_TYPE_NONE, 0, &own[i])) return 4; if (hsa_amd_vmem_export_shareable_handle(&fd[i], own[i], 0)) return 5; }
        rlimit rl; getrlimit(RLIMIT_NOFILE, &rl); const rlim_t was = rl.rlim_cur;
        rl.rlim_cur = 0; { DIR* d = opendir("/proc/self/fd"); dirent* e; while ((e = readdir(d))) { int v = atoi(e->d_name); if ((rlim_t)v > rl.rlim_cur) rl.rlim_cur = v; } closedir(d); }
        rl.rlim_cur += 1 + 20; setrlimit(RLIMIT_NOFILE, &rl);
        printf("open fds %d, soft limit now %lu (20 free)\n", nfds(), (unsigned long)rl.rlim_cur);
        for (int i = 0; i < N; ++i) {
            hsa_status_t s = hsa_amd_vmem_import_shareable_handle(fd[i], &imp[i]);
            if (s) { printf("import %d: %s, fds %d\n", i, S(s), nfds()); break; }
            close(fd[i]);   // as the engine's ChunkList does after the batch: the count stays, ROCr holds a dup
        }
        rl.rlim_cur = was; setrlimit(RLIMIT_NOFILE, &rl);
        printf("fds after closing every received descriptor of the imported ones: %d\n", nfds());
    } else if (!strcmp(t, "release")) {   // does an imported handle's fd go away if released while mapped?
        hsa_amd_vmem_alloc_handle_t own, imp; int fd;
        hsa_amd_vmem_handle_create(vram, G, MEMORY_TYPE_NONE, 0, &own); hsa_amd_vmem_export_shareable_handle(&fd, own, 0);
        int f0 = nfds();
        printf("import %s\n", S(hsa_amd_vmem_import_shareable_handle(fd, &imp))); close(fd);
        void* va = nullptr; printf("reserve %s\n", S(hsa_amd_vmem_address_reserve(&va, G, 0, 0)));
        printf("fds: before import %d (with the received one), after import+close %d\n", f0, nfds());
        printf("map %s\n", S(hsa_amd_vmem_map(va, G, 0, imp, 0)));
        hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
        printf("set_access %s; fds %d\n", S(hsa_amd_vmem_set_access(va, G, &acc, 1)), nfds());
        printf("release while mapped %s; fds %d\n", S(hsa_amd_vmem_handle_release(imp)), nfds());
        printf("unmap %s; fds %d\n", S(hsa_amd_vmem_unmap(va, G)), nfds());
        printf("release after unmap %s; fds %d\n", S(hsa_amd_vmem_handle_release(imp)), nfds());
    } else if (!strcmp(t, "slices")) {    // one 64 MiB block, mapped 2 MiB at a time by offset; one slice unmapped
        const size_t B = 64u << 20;
        hsa_amd_vmem_alloc_handle_t own, imp; int fd;
        printf("create %s\n", S(hsa_amd_vmem_handle_create(vram, B, MEMORY_TYPE_NONE, 0, &own)));
        hsa_amd_vmem_export_shareable_handle(&fd, own, 0);
        printf("import %s\n", S(hsa_amd_vmem_import_shareable_handle(fd, &imp))); close(fd);
        void* va = nullptr; hsa_amd_vmem_address_reserve(&va, B, 0, 0);
        hsa_amd_memory_access_desc_t acc{ HSA_ACCESS_PERMISSION_RW, gpu };
        printf("map slice 0 (offset 0) %s\n", S(hsa_amd_vmem_map(va, G, 0, imp, 0)));
        printf("map slice 1 (offset 2M) %s\n", S(hsa_amd_vmem_map((char*)va + G, G, G, imp, 0)));
        printf("set_access slice 0 %s, slice 1 %s\n", S(hsa_amd_vmem_set_access(va, G, &acc, 1)), S(hsa_amd_vmem_set_access((char*)va + G, G, &acc, 1)));
        printf("unmap slice 0 %s, slice 1 %s\n", S(hsa_amd_vmem_unmap(va, G)), S(hsa_amd_vmem_unmap((char*)va + G, G)));
        printf("map whole %s\n", S(hsa_amd_vmem_map(va, B, 0, imp, 0)));
        printf("set_access whole %s\n", S(hsa_amd_vmem_set_access(va, B, &acc, 1)));
        printf("unmap first 2M of whole %s\n", S(hsa_amd_vmem_unmap(va, G)));
        printf("unmap whole %s\n", S(hsa_amd_vmem_unmap(va, B)));
        printf("release %s\n", S(hsa_amd_vmem_handle_release(imp)));
    }
    return 0;
}
