"""y = x * rsqrt(mean(x^2) + eps) * w, bf16 rows of n (libref rmsnorm, libr4d rmsnorm_bf16).

  plain     examples/norm/rms_norm.py's whole-row form: a block a row, the row in registers
  autotune  the same over rows a block and threads, plus the split-K form over its K tile
Compare with:  r4d_selftest libr4d.so --perfops M K
"""
import argparse, itertools, json
import torch
import tilelang
import tilelang.language as T
from common import *

EPS = 1e-6


def build(M, N, blk_m, threads, blk_k=0, dtype=T.bfloat16):
    acc = T.float32

    if not blk_k:
      @T.prim_func
      def rms(X: T.Tensor((M, N), dtype), W: T.Tensor((N,), dtype), Y: T.Tensor((M, N), dtype)):
          with T.Kernel(T.ceildiv(M, blk_m), threads=threads) as bx:
              A_local = T.alloc_fragment((blk_m, N), acc)
              A_pow = T.alloc_fragment((blk_m, N), acc)
              A_sum = T.alloc_fragment((blk_m,), acc)
              for i, j in T.Parallel(blk_m, N):
                  A_local[i, j] = T.cast(X[bx * blk_m + i, j], acc)
              for i, j in T.Parallel(blk_m, N):
                  A_pow[i, j] = A_local[i, j] * A_local[i, j]
              T.reduce_sum(A_pow, A_sum, dim=1)
              for i in T.Parallel(blk_m):
                  A_sum[i] = T.rsqrt(A_sum[i] / N + EPS)
              for i, j in T.Parallel(blk_m, N):
                  Y[bx * blk_m + i, j] = T.cast(A_local[i, j] * A_sum[i] * T.cast(W[j], acc), dtype)
      return rms

    @T.prim_func
    def rms_splitk(X: T.Tensor((M, N), dtype), W: T.Tensor((N,), dtype), Y: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(M, blk_m), threads=threads) as bx:
            A_shared = T.alloc_shared((blk_m, blk_k), dtype)
            A_local = T.alloc_fragment((blk_m, blk_k), acc)
            A_sum = T.alloc_fragment((blk_m,), acc)
            nk = T.ceildiv(N, blk_k)
            T.clear(A_local)
            for k in T.Serial(nk):
                T.copy(X[bx * blk_m, k * blk_k], A_shared)
                for i, j in T.Parallel(blk_m, blk_k):
                    A_local[i, j] += T.cast(A_shared[i, j], acc) * T.cast(A_shared[i, j], acc)
            T.reduce_sum(A_local, A_sum, dim=1)
            for i in T.Parallel(blk_m):
                A_sum[i] = T.rsqrt(A_sum[i] / N + EPS)
            for k in T.Serial(nk):
                T.copy(X[bx * blk_m, k * blk_k], A_shared)
                for i, j in T.Parallel(blk_m, blk_k):
                    Y[bx * blk_m + i, k * blk_k + j] = T.cast(
                        T.cast(A_shared[i, j], acc) * A_sum[i] * T.cast(W[k * blk_k + j], acc), dtype)

    return rms_splitk


PLAIN = dict(blk_m=1, threads=128)


def grid(M, N):
    out = [dict(blk_m=m, threads=t) for m, t in itertools.product([1, 2, 4], [64, 128, 256, 512, 1024]) if m <= M]
    out += [dict(blk_m=m, threads=t, blk_k=k)
            for m, t, k in itertools.product([1, 2, 4], [128, 256], [256, 512, 1024]) if m <= M and k <= N]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("M", type=int); ap.add_argument("K", type=int)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    M, N = a.M, a.K
    torch.manual_seed(0)
    x = torch.randn(M, N, device=DEV, dtype=torch.bfloat16)
    w = (1 + 0.1 * torch.randn(N, device=DEV)).to(torch.bfloat16)
    y = torch.empty(M, N, device=DEV, dtype=torch.bfloat16)
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()
    print(f"rmsnorm bf16 M={M} K={N}, {a.iters} launches, no host sync between, busy {busy()}%")
    res = []
    for c in ([PLAIN] if not a.tune else grid(M, N)):
        try:
            kern = tilelang.compile(build(M, N, **c), out_idx=None, target="auto")
            kern(x, w, y)
            torch.cuda.synchronize()
            err = (y.float() - ref).abs().max().item()
            us = best_of(lambda i: kern(x, w, y), a.iters, 3)
        except Exception as e:
            print("  skip", json.dumps(c), str(e).splitlines()[-1][:120], flush=True)
            continue
        res.append((us, err, c))
        print(f"  {us:8.2f} us {M * N * 4 / us / 1e3:7.1f} GB/s  maxerr {err:.1e}  {json.dumps(c)}", flush=True)
    res.sort(key=lambda r: r[0])
    print("best (maxerr < 0.05):")
    for us, err, c in [r for r in res if r[1] < 0.05][:5]:
        print(f"  {us:8.2f} us {M * N * 4 / us / 1e3:7.1f} GB/s  maxerr {err:.1e}  {json.dumps(c)}")


if __name__ == "__main__":
    main()
