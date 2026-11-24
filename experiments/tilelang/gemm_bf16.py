"""y[M,N] = a[M,K] . w[N,K]^T in bf16 (libref gemm_nt, libr4d gemm_bf16_nt_{m16,m64,tiled}).

  plain     the kernel as TileLang's quickstart writes it, one fixed configuration
  autotune  the same body searched over examples/gemm/example_gemm_autotune.py's grid
Compare with:  r4d_selftest libr4d.so --perfbf16 N K M
"""
import argparse, itertools, json, sys
import torch
import tilelang
import tilelang.language as T
from common import *


def build(M, N, K, block_M, block_N, block_K, num_stages, thread_num, enable_rasteration,
          dtype=T.bfloat16, accum_dtype=T.float32):
    @T.prim_func
    def gemm_bf16(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=thread_num) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_N, block_K), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            C_shared = T.alloc_shared((block_M, block_N), dtype)
            T.use_swizzle(panel_size=10, enable=enable_rasteration)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[bx * block_N, k * block_K], B_shared)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
            T.copy(C_local, C_shared)
            T.copy(C_shared, C[by * block_M, bx * block_N])

    return gemm_bf16


PLAIN = dict(block_M=128, block_N=128, block_K=32, num_stages=3, thread_num=128, enable_rasteration=True)


def grid(M):
    # The example's grid, with two changes found on a first pass over all of it at M = 1024:
    # row tiles of 32 (its best was block_M = 32) and stages 0 and 2 only (0..3 timed within 1%).
    bm = [32, 64, 128, 256] if M >= 256 else [b for b in (16, 32, 64) if b <= max(16, M)]
    return [dict(block_M=a, block_N=b, block_K=c, num_stages=d, thread_num=e, enable_rasteration=f)
            for a, b, c, d, e, f in itertools.product(bm, [64, 128, 256], [32, 64], [0, 2],
                                                      [128, 256], [True, False])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int); ap.add_argument("K", type=int); ap.add_argument("M", type=int)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--cfg", help="one configuration as JSON (a tuned result)")
    ap.add_argument("--rand", action="store_true", help="random operands instead of bf16_perf's pattern")
    a = ap.parse_args()
    N, K, M = a.N, a.K, a.M
    w, copies = bf16_weights(N, K)
    x = bf16_acts(M, K)
    if a.rand:
        torch.manual_seed(0)
        w = (torch.rand_like(w[0].float()) * 2 - 1).to(torch.bfloat16).unsqueeze(0).repeat(copies, 1, 1).contiguous()
        x = (torch.rand_like(x.float()) * 2 - 1).to(torch.bfloat16)
    y = torch.empty(M, N, device=DEV, dtype=torch.bfloat16)
    ref = (x.float() @ w[0].float().T)
    flop = 2.0 * M * N * K
    print(f"bf16 GEMM N={N} K={K} M={M}  {copies} copies, {a.iters} iters, busy {busy()}%")

    def run(cfg):
        k = tilelang.compile(build(M, N, K, **cfg), out_idx=None, target="auto")
        k(x, w[0], y)
        torch.cuda.synchronize()
        err = (y.float() - ref).abs().max().item() / max(1e-9, ref.abs().max().item())
        us = best_of(lambda i: k(x, w[i % copies], y), a.iters, 3)
        return us, err

    cfgs = [json.loads(a.cfg)] if a.cfg else [PLAIN] if not a.tune else grid(M)
    res = []
    for c in cfgs:
        try:
            us, err = run(c)
        except Exception as e:
            print("  skip", json.dumps(c), str(e).splitlines()[-1][:100], flush=True)
            continue
        res.append((us, err, c))
        print(f"  {us:9.1f} us {flop / us / 1e6:7.1f} TFLOP/s {N * K * 2 / us / 1e3:7.1f} GB/s  relerr {err:.1e}  {json.dumps(c)}", flush=True)
    res.sort(key=lambda r: r[0])
    print("best:")
    for us, err, c in res[:a.top]:
        print(f"  {us:9.1f} us {flop / us / 1e6:7.1f} TFLOP/s {N * K * 2 / us / 1e3:7.1f} GB/s  relerr {err:.1e}  {json.dumps(c)}")


if __name__ == "__main__":
    main()
