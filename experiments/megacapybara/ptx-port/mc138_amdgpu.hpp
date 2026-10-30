// Test adapter for the pinned, translated gfx1201 code objects; not an engine ABI.
// Derived kernel signatures: MegaCapybara, Copyright (c) 2026 Perkel's Software Corner.
// MIT: ../recovered-v1.38/LICENSE.MegaCapybara.txt
#pragma once
#include <hip/hip_runtime_api.h>
#include "../recovered-v1.38/mc138_kernel_args.hpp"

namespace mc138 {
template<class Args>
class AmdKernel {
    hipModule_t module_{};
    hipFunction_t function_{};
public:
    AmdKernel() = default;
    AmdKernel(const AmdKernel&) = delete;
    AmdKernel& operator=(const AmdKernel&) = delete;
    ~AmdKernel() { if (module_) (void)hipModuleUnload(module_); }
    hipError_t load(const char* code_object) {
        if (module_) return hipErrorInvalidValue;
        auto status = hipModuleLoad(&module_,code_object);
        if (status != hipSuccess) return status;
        status = hipModuleGetFunction(&function_,module_,Args::symbol);
        if (status != hipSuccess) {
            (void)hipModuleUnload(module_);
            module_ = nullptr;
        }
        return status;
    }
    hipError_t launch(Args& args,unsigned gx,unsigned gy,unsigned gz,
                      hipStream_t stream=nullptr) const {
        if (!function_ || !gx || !gy || !gz) return hipErrorInvalidValue;
        auto addresses = args.addresses();
        return hipModuleLaunchKernel(function_,gx,gy,gz,256,1,1,0,stream,addresses.data(),nullptr);
    }
};
// Pairs: AmdKernel<Qwen38SelectorPairsArgs>::launch(args,7,16,sequences).
// Walk: AmdKernel<Qwen38SelectorWalkArgs>::launch(args,sequences,1,1).
// Call hipInit first; use genuine HIP allocations and check every returned error.
// Hash/architecture validation belongs to the caller; see amd-code/manifest.json.
}
