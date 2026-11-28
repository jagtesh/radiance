/* lq_chol_gpu.hip -- GPTQ's Hessian factorisation on the card (lq_gpu.h, gpu_inv_upper).
 *
 * factor_impl (lq_gptq.cpp) turns the damped Hessian H into U, upper, with U^T U = H^-1. On the host
 * that is LAPACK's dpotrf and dtrtri where OpenBLAS is installed, and otherwise single-threaded
 * loops that take hours on a wide down projection (9216 at Qwen3.5-4B, 21504 on larger models),
 * leaving the card idle while a trellis recipe's Viterbi waits for its factor. Here the same two
 * LAPACK steps run on the card through rocSOLVER, in f64 and column-major lower, on the reversed
 * matrix exactly as inv_upper_lapack forms them: J H J = L L^T, U = J L^-1 J. Only the
 * O(K^2) reversal and read-back stay on the host.
 *
 * The factor is rocSOLVER's, not LAPACK's: the two agree to f64 rounding, so U (stored in f32)
 * matches the host's to well under the damping, but not bit for bit.
 */
#include "lq_gpu.h"

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <algorithm>
#include <cmath>
#include <mutex>

namespace lq {

int gpu_inv_upper(std::vector<double>& a, int64_t k, float* u, std::string* why) {
    if (!gpu_enabled()) { *why = "no card was named (--gpus)"; return RAD_E_UNSUPPORTED; }
    /* One factor at a time on the first card: rad-convert runs weights side by side, and two K^2
     * f64 matrices of a wide projection (680 MB each at K 9216) beside the trellis jobs is room
     * enough, more is not needed for a step that takes a second. */
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    const int dev = gpu_devices().front();
    const int n = (int)k;
    const size_t bytes = (size_t)k * (size_t)k * sizeof(double);
    auto fail = [&](const char* what, int code) {
        *why = std::string(what) + " failed (" + std::to_string(code) + ")";
        return RAD_E_DEVICE;
    };
    if (hipSetDevice(dev) != hipSuccess) return fail("hipSetDevice", dev);
    std::reverse(a.begin(), a.end());
    double* d = nullptr;
    rocblas_int* info = nullptr;
    rocblas_handle h = nullptr;
    int rc = RAD_OK;
    rocblas_int hinfo = 0;
    if (hipMalloc(&d, bytes) != hipSuccess || hipMalloc(&info, sizeof(rocblas_int)) != hipSuccess) {
        rc = fail("hipMalloc", (int)(bytes >> 20));
    } else if (rocblas_create_handle(&h) != rocblas_status_success) {
        rc = fail("rocblas_create_handle", 0);
    } else if (hipMemcpy(d, a.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
        rc = fail("hipMemcpy H2D", 0);
    } else {
        rocblas_status s = rocsolver_dpotrf(h, rocblas_fill_lower, n, d, n, info);
        if (s != rocblas_status_success) rc = fail("rocsolver_dpotrf", (int)s);
        if (rc == RAD_OK && hipMemcpy(&hinfo, info, sizeof hinfo, hipMemcpyDeviceToHost) == hipSuccess &&
            hinfo != 0) {
            *why = "the Hessian is not positive definite (potrf info " + std::to_string(hinfo) + ")";
            rc = RAD_E_INVAL;
        }
        if (rc == RAD_OK) {
            s = rocsolver_dtrtri(h, rocblas_fill_lower, rocblas_diagonal_non_unit, n, d, n, info);
            if (s != rocblas_status_success) rc = fail("rocsolver_dtrtri", (int)s);
            if (rc == RAD_OK && hipMemcpy(&hinfo, info, sizeof hinfo, hipMemcpyDeviceToHost) == hipSuccess &&
                hinfo != 0) {
                *why = "the factor is singular (trtri info " + std::to_string(hinfo) + ")";
                rc = RAD_E_INVAL;
            }
        }
        if (rc == RAD_OK && hipMemcpy(a.data(), d, bytes, hipMemcpyDeviceToHost) != hipSuccess)
            rc = fail("hipMemcpy D2H", 0);
    }
    if (h) rocblas_destroy_handle(h);
    if (info) (void)hipFree(info);
    if (d) (void)hipFree(d);
    if (rc != RAD_OK) return rc;

    /* inv_upper_lapack's read-back: U[i][j] = L^-1[K-1-i][K-1-j], column-major (r, c) at r + c*k. */
    const double* l = a.data();
    bool ok = true;
#pragma omp parallel for schedule(static) reduction(&& : ok)
    for (int64_t i = 0; i < k; ++i) {
        float* ur = u + i * k;
        for (int64_t j = 0; j < i; ++j) ur[j] = 0.0f;
        for (int64_t j = i; j < k; ++j) ur[j] = (float)l[(k - 1 - i) + (k - 1 - j) * k];
        ok = ok && ur[i] > 0.0f && std::isfinite(ur[i]);
    }
    if (!ok) { *why = "the inverse factor has a non-positive or non-finite diagonal"; return RAD_E_INVAL; }
    return RAD_OK;
}

}  /* namespace lq */
