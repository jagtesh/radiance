// Calls ONLY three hash-pinned, audited relocation-free MC 1.38 CPU routines.
// Does not dlopen the engine, run its constructors, or invoke CUDA.
#include "mc138_cpu_leaves.hpp"
#include "mc138_kernel_args.hpp"
#include "mc138_symbols.hpp"
#include "mc138_observed_layouts.hpp"
#include <sys/mman.h>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#if !defined(__x86_64__) || !defined(__linux__)
#error This pinned machine-code probe requires Linux x86-64 SysV ABI.
#endif

struct Leaf {
    void* memory;
    template <size_t N> explicit Leaf(const std::array<unsigned char,N>& code) {
        memory = mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        if (memory == MAP_FAILED) throw std::runtime_error("mmap failed");
        std::memcpy(memory,code.data(),N);
        if (mprotect(memory,4096,PROT_READ|PROT_EXEC)) {
            munmap(memory,4096); throw std::runtime_error("mprotect failed");
        }
    }
    ~Leaf() { munmap(memory,4096); }
    Leaf(const Leaf&) = delete;
    Leaf& operator=(const Leaf&) = delete;
};

int main() {
    try {
        mc138::Qwen38SelectorWalkArgs walk{};
        mc138::Qwen38SelectorPairsArgs pairs{};
        if (walk.addresses().size()!=12 || pairs.addresses().size()!=8 ||
            sizeof(mc138::host_symbols)/sizeof(mc138::host_symbols[0])!=4729)
            throw std::runtime_error("generated signature catalogue changed");
        Leaf mtp(mc138::mtp_sample_scratch_code), attn(mc138::flash_attn_scratch_code),
             dn(mc138::flash_dn_prompt_scratch_code);
        auto sample = reinterpret_cast<mc138::Scratch2Bits>(mtp.memory);
        auto attention = reinterpret_cast<mc138::Scratch2Bits>(attn.memory);
        auto prompt = reinterpret_cast<mc138::Scratch1Bits>(dn.memory);
        int cases = 0;
        for (int rows : {0,1,2,8,16,128}) for (int n : {0,1,15,16,17,2047,2048,2049,248320}) {
            const auto want = std::uint64_t(rows)*(std::uint64_t(n)+32*((n+2047)/2048));
            if (sample(rows,n)!=want) throw std::runtime_error("MTP scratch mismatch");
            if (attention(rows,n)!=std::uint64_t(rows)*n*8256) throw std::runtime_error("attention scratch mismatch");
            if (prompt(n)!=std::uint64_t((n+15)/16)*405696) throw std::runtime_error("delta prompt scratch mismatch");
            cases += 3;
        }
        std::printf("{\"passed\":true,\"cases\":%d,\"original_cpu_leaves_called\":3,\"cuda_loaded\":false}\n",cases);
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
