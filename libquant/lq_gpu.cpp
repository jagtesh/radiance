/* lq_gpu.cpp -- the host-only build's answer to lq_gpu.h: no card path (lq_tcq_gpu.hip is built
 * only where radiance has a device build). */
#include "lq_gpu.h"

#ifndef LQ_CARD
namespace lq {

int gpu_set_devices(const int*, int n) { return n > 0 ? RAD_E_UNSUPPORTED : RAD_OK; }

bool gpu_enabled() { return false; }

const std::vector<int>& gpu_devices() {
    static const std::vector<int> none;
    return none;
}

int m2xfp_gpu(const float*, int64_t, int64_t, int, int, uint8_t*, uint8_t*, uint8_t*,
              std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

int gpu_inv_upper(std::vector<double>&, int64_t, float*, std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

int autoround_gpu(const Grid&, const float*, int64_t, int64_t, const float*, const float*, int,
                  double, const char*, float*, float*, float*, std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

std::string search_gpu_refusal(const Grid&) { return "this libquant was built without a device path"; }

int search_gpu(const Grid&, float*, int64_t, int64_t, const float*, Searched*, std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

int paro_gpu(const ParoGpuJob&, std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

int gptq_tcq_gpu(const Grid&, float*, int32_t*, Scales&, int64_t, int64_t, const float*, bool,
                 std::string* why) {
    *why = "this libquant was built without a device path";
    return RAD_E_UNSUPPORTED;
}

}  /* namespace lq */
#endif
