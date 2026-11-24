"""y[N] = w[N,K] . a[K] in bf16: the decode shape (M = 1) of libref gemm_nt, libr4d
gemm_bf16_nt_m16. One token reads the whole weight, so this is a memory-stream kernel.

  plain     examples/gemv's naive form: a thread a row, a serial K loop
  autotune  its split-K forms (threads across K, vectorised loads, block reduce) over a grid
Compare with:  r4d_selftest libr4d.so --perfbf16 N K 1
"""
import argparse, itertools, json
import torch
import tilelang
import tilelang.language as T
from common import *


def build(N, K, form, BLOCK_N, reduce_threads=1, TILE_K=8, dtype=T.bfloat16):
    acc = T.float32
    BLOCK_K = reduce_threads * TILE_K

    @T.prim_func
    def naive(A: T.Tensor((K,), dtype), B: T.Tensor((N, K), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(T.ceildiv(N, BLOCK_N), threads=BLOCK_N) as bn:
            tn = T.get_thread_binding(0)
            C_reg = T.alloc_local((1,), acc)
            T.clear(C_reg)
            for k in T.serial(K):
                C_reg[0] += A[k].astype(acc) * B[bn * BLOCK_N + tn, k].astype(acc)
            C[bn * BLOCK_N + tn] = C_reg[0]

    @T.prim_func
    def splitk(A: T.Tensor((K,), dtype), B: T.Tensor((N, K), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(T.ceildiv(N, BLOCK_N), threads=(BLOCK_N, reduce_threads)) as bn:
            tn = T.get_thread_binding(0)
            tk = T.get_thread_binding(1)
            A_local = T.alloc_local((TILE_K,), dtype)
            B_local = T.alloc_local((TILE_K,), dtype)
            C_accum = T.alloc_local((1,), acc)
            T.clear(C_accum)
            for bk in T.serial(T.ceildiv(K, BLOCK_K)):
                for k in T.vectorized(TILE_K):
                    A_local[k] = A[bk * BLOCK_K + tk * TILE_K + k]
                    B_local[k] = B[bn * BLOCK_N + tn, bk * BLOCK_K + tk * TILE_K + k]
                for k in T.serial(TILE_K):
                    C_accum[0] += A_local[k].astype(acc) * B_local[k].astype(acc)
            C_reduced = T.alloc_local((1,), acc)
            with T.attr(
                T.comm_reducer(lambda x, y: x + y, [T.cast(0, acc)]),
                "reduce_scope",
                T.reinterpret(T.uint64(0), dtype="handle"),
            ):
                T.evaluate(T.tvm_thread_allreduce(T.uint32(1), C_accum[0], True, C_reduced[0], tk, dtype="handle"))
            C[bn * BLOCK_N + tn] = C_reduced[0]

    return naive if form == "naive" else splitk


PLAIN = dict(form="naive", BLOCK_N=128)


def grid(N, K):
    out = [dict(form="naive", BLOCK_N=b) for b in (32, 64, 128, 256)]
    for bn, rt, tk in itertools.product([1, 2, 4, 8, 16, 32], [16, 32, 64, 128, 256], [4, 8, 16]):
        if bn * rt <= 1024 and K % (rt * tk) == 0 and N % bn == 0:
            out.append(dict(form="splitk", BLOCK_N=bn, reduce_threads=rt, TILE_K=tk))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int); ap.add_argument("K", type=int)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    N, K = a.N, a.K
    w, copies = bf16_weights(N, K)
    x = bf16_acts(1, K).reshape(K)
    y = torch.empty(N, device=DEV, dtype=torch.bfloat16)
    ref = w[0].float() @ x.float()
    print(f"bf16 GEMV N={N} K={K}  {copies} copies, {a.iters} iters, busy {busy()}%")
    res = []
    for c in ([PLAIN] if not a.tune else grid(N, K)):
        try:
            kern = tilelang.compile(build(N, K, **c), out_idx=None, target="auto")
            kern(x, w[0], y)
            torch.cuda.synchronize()
            err = (y.float() - ref).abs().max().item() / max(1e-9, ref.abs().max().item())
            us = best_of(lambda i: kern(x, w[i % copies], y), a.iters, 3)
        except Exception as e:
            print("  skip", json.dumps(c), str(e).splitlines()[-1][:120], flush=True)
            continue
        res.append((us, err, c))
        print(f"  {us:8.1f} us {N * K * 2 / us / 1e3:7.1f} GB/s  relerr {err:.1e}  {json.dumps(c)}", flush=True)
    res.sort(key=lambda r: r[0])
    print("best (relerr < 0.02):")
    for us, err, c in [r for r in res if r[1] < 0.02][:5]:
        print(f"  {us:8.1f} us {N * K * 2 / us / 1e3:7.1f} GB/s  relerr {err:.1e}  {json.dumps(c)}")


if __name__ == "__main__":
    main()
