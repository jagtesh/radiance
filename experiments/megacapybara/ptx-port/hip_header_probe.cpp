// Exercise the recovered C++ carriers and direct-HIP code-object adapter.
#include "mc138_amdgpu.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Allocations {
    std::vector<void*> pointers;
    ~Allocations() { for (auto p:pointers) (void)hipFree(p); }
    template<class T> std::uint64_t upload(const std::vector<T>& values) {
        void* p{};
        check(hipMalloc(&p,values.size()*sizeof(T)));
        pointers.push_back(p);
        check(hipMemcpy(p,values.data(),values.size()*sizeof(T),hipMemcpyHostToDevice));
        return reinterpret_cast<std::uint64_t>(p);
    }
    template<class T> void download(std::vector<T>& values,std::uint64_t p) {
        check(hipMemcpy(values.data(),reinterpret_cast<void*>(p),values.size()*sizeof(T),hipMemcpyDeviceToHost));
    }
};
struct alignas(8) Settings {
    float temperature,top_p;
    std::uint64_t key;
    std::uint32_t bypass,unobserved;
};
static_assert(sizeof(Settings)==24);

int main(int argc,char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: hip_header_probe PAIRS.hsaco WALK.hsaco");
    check(hipInit(0));
    check(hipSetDevice(0));
    // All dot products are 256; first-candidate tie-breaking has an exact oracle.
    std::vector<float> base(112,0),features(2048,1),edges(1792,-999),q(112,-999),mass(7,-999);
    std::vector<int> ids(112),mapping(257),anchors(1,0),path(8,-999),mapped(112,-999);
    for (int i=0;i<112;++i) ids[i]=i;
    for (int i=0;i<257;++i) mapping[i]=256-i;
    std::vector<std::uint16_t> table(257*256,0x3f80);
    Allocations allocations;
    mc138::Qwen38SelectorPairsArgs pairs{
        allocations.upload(base),allocations.upload(ids),allocations.upload(features),
        allocations.upload(table),allocations.upload(table),allocations.upload(mapping),
        allocations.upload(anchors),allocations.upload(edges)};
    mc138::AmdKernel<mc138::Qwen38SelectorPairsArgs> pair_kernel;
    check(pair_kernel.load(argv[1]));
    check(pair_kernel.launch(pairs,7,16,1));
    check(hipDeviceSynchronize());
    allocations.download(edges,pairs.p7);
    for (int i=0;i<1792;++i) {
        const float expected=(i>=16 && i<256)?-999.0f:256.0f;
        if (edges[i] != expected) throw std::runtime_error("pair carrier output mismatch");
    }
    std::vector<Settings> settings{{0,1,42,0,0xdeadbeef}};
    mc138::Qwen38SelectorWalkArgs walk{
        pairs.p0,pairs.p1,pairs.p2,pairs.p3,pairs.p4,pairs.p5,pairs.p6,
        allocations.upload(settings),allocations.upload(path),allocations.upload(q),
        allocations.upload(mapped),allocations.upload(mass)};
    mc138::AmdKernel<mc138::Qwen38SelectorWalkArgs> walk_kernel;
    check(walk_kernel.load(argv[2]));
    check(walk_kernel.launch(walk,1,1,1));
    check(hipDeviceSynchronize());
    allocations.download(path,walk.p8);
    allocations.download(q,walk.p9);
    allocations.download(mapped,walk.p10);
    allocations.download(mass,walk.p11);
    for (int pos=0;pos<7;++pos) {
        if (path[pos]!=mapping[ids[pos*16]] || mass[pos]!=1.0f/16)
            throw std::runtime_error("walk carrier path/mass mismatch");
        for (int k=0;k<16;++k)
            if (q[pos*16+k] != float(k==0) || mapped[pos*16+k]!=mapping[ids[pos*16+k]])
                throw std::runtime_error("walk carrier Q/mapping mismatch");
    }
    if (path[7]!=-999) throw std::runtime_error("walk overwrote reserved path slot");
    std::puts("{\"passed\":true,\"kernel_carriers_tested\":2,\"cuda_or_zluda_linked\":false}");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
