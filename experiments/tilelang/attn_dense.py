"""Dense multi-head attention, bf16, head_dim 128, non-causal (libref attn_dense, libr4d
attn_dense_h128_bf16): out[i,h,:] = softmax_j(q[i,h].k[j,h] * scale) . v[j,h,:].

  plain     flash attention as one would first write it: a block a (query tile, head), online softmax
  autotune  examples/amd/example_amd_flash_attn_fwd.py's split-q form and its RDNA grid
Compare with:  r4d_selftest libr4d.so --perfattn M HEADS
"""
import argparse, itertools, json
import torch
import tilelang
import tilelang.rocm.language as T
from tilelang.tileop.base import GemmWarpPolicy
from common import *

DIM = 128


def build(seq_len, heads, block_M, block_N, threads, num_stages, num_split_q=0, enable_rasterization=False,
          panel_size=8, qk_w=8, v_w=4, dtype=T.bfloat16):
    """num_split_q = 0: one block a query tile. Otherwise each block walks query tiles
    b_split, b_split + num_split_q, ... (the AMD example's form)."""
    scale = (1.0 / DIM) ** 0.5
    accum_dtype = T.float32
    shape = [seq_len, heads, DIM]
    nq = -(-seq_len // block_M)
    gx = num_split_q if num_split_q else nq
    step = num_split_q if num_split_q else nq

    @T.prim_func
    def attn(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(shape, dtype),
        Output: T.Tensor(shape, dtype),
    ):
        with T.Kernel(gx, heads, threads=threads) as (b_split, by):
            T.use_swizzle(panel_size, enable=enable_rasterization)
            bx = T.alloc_var(T.int32)
            bx = b_split
            while bx < nq:
                acc_o = T.alloc_fragment([block_M, DIM], accum_dtype)
                m_i = T.alloc_fragment([block_M], accum_dtype)
                l_i = T.alloc_fragment([block_M], accum_dtype)
                T.fill(acc_o, 0)
                T.fill(m_i, -T.infinity(accum_dtype))
                T.fill(l_i, 0)
                current_bx = bx
                q0 = current_bx * block_M
                Q_shared = T.alloc_shared([block_M, DIM], dtype)
                K_shared = T.alloc_shared([block_N, DIM], dtype)
                V_shared = T.alloc_shared([block_N, DIM], dtype)
                # WMMA's D and A register layouts differ: P goes through LDS (the AMD example).
                P_shared = T.alloc_shared([block_M, block_N], dtype)
                acc_s_cast = T.alloc_fragment([block_M, block_N], dtype)
                acc_s = T.alloc_fragment([block_M, block_N], accum_dtype)
                m_prev = T.alloc_fragment([block_M], accum_dtype)
                scale_factor = T.alloc_fragment([block_M], accum_dtype)
                row_sum = T.alloc_fragment([block_M], accum_dtype)
                T.copy(Q[q0 : q0 + block_M, by, :], Q_shared, coalesced_width=qk_w)
                for k in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=num_stages):
                    kv = k * block_N
                    T.copy(K[kv : kv + block_N, by, :], K_shared, coalesced_width=qk_w)
                    T.copy(V[kv : kv + block_N, by, :], V_shared, coalesced_width=v_w)
                    T.clear(acc_s)
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=GemmWarpPolicy.FullRow)
                    T.copy(m_i, m_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for i in T.Parallel(block_M):
                        m_i[i] = T.max(m_i[i], m_prev[i])
                    for i in T.Parallel(block_M):
                        sf = T.exp(m_prev[i] * scale - m_i[i] * scale)
                        l_i[i] *= sf
                        scale_factor[i] = sf
                    for i, j in T.Parallel(block_M, DIM):
                        acc_o[i, j] *= scale_factor[i]
                    for i, j in T.Parallel(block_M, block_N):
                        acc_s[i, j] = T.exp(acc_s[i, j] * scale - m_i[i] * scale)
                    T.reduce_sum(acc_s, row_sum, dim=1)
                    for i in T.Parallel(block_M):
                        l_i[i] += row_sum[i]
                    for i, j in T.Parallel(block_M, block_N):
                        P_shared[i, j] = T.cast(acc_s[i, j], dtype)
                    T.copy(P_shared, acc_s_cast)
                    T.gemm(acc_s_cast, V_shared, acc_o, policy=GemmWarpPolicy.FullRow)
                l_inv = T.alloc_fragment([block_M], accum_dtype)
                for i in T.Parallel(block_M):
                    safe_l = T.if_then_else(l_i[i] > 1e-6, l_i[i], 1.0)
                    l_inv[i] = 1.0 / safe_l
                for i, j in T.Parallel(block_M, DIM):
                    Output[q0 + i, by, j] = acc_o[i, j] * l_inv[i]
                bx = current_bx + step

    return attn


PLAIN = dict(block_M=32, block_N=32, threads=64, num_stages=0)


def grid(seq_len):
    out = []
    for m, n, t, s, p in itertools.product([16, 32], [16, 32], [32, 64], [0, 16, 32, 64], [7, 8]):
        if s == 0 and p == 8:
            continue
        out.append(dict(block_M=m, block_N=n, threads=t, num_stages=0, num_split_q=s,
                        enable_rasterization=s != 0, panel_size=p))
    # Beyond the example's grid: bigger tiles, in case the 32x32 limit it documents has gone.
    for m, n, t in [(64, 64, 128), (64, 32, 128), (128, 64, 256), (32, 64, 64)]:
        out.append(dict(block_M=m, block_N=n, threads=t, num_stages=0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("M", type=int); ap.add_argument("H", type=int)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    M, H = a.M, a.H
    torch.manual_seed(0)
    q, k, v = (torch.randn(M, H, DIM, device=DEV, dtype=torch.bfloat16) for _ in range(3))
    o = torch.empty(M, H, DIM, device=DEV, dtype=torch.bfloat16)
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / DIM ** 0.5
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v.float())
    flop = 4.0 * M * M * DIM * H
    print(f"dense attention {M} rows x {H} heads x {DIM}, {a.iters} iters, busy {busy()}%")
    res = []
    for c in ([PLAIN] if not a.tune else grid(M)):
        try:
            kern = tilelang.compile(build(M, H, **c), out_idx=None, target="auto")
            kern(q, k, v, o)
            torch.cuda.synchronize()
            err = (o.float() - ref).abs().max().item()
            us = best_of(lambda i: kern(q, k, v, o), a.iters, 3)
        except Exception as e:
            print("  skip", json.dumps(c), str(e).splitlines()[-1][:120], flush=True)
            continue
        res.append((us, err, c))
        print(f"  {us / 1e3:8.3f} ms {flop / us / 1e6:7.1f} TFLOP/s  maxerr {err:.1e}  {json.dumps(c)}", flush=True)
    res.sort(key=lambda r: r[0])
    print("best (maxerr < 0.05):")
    for us, err, c in [r for r in res if r[1] < 0.05][:5]:
        print(f"  {us / 1e3:8.3f} ms {flop / us / 1e6:7.1f} TFLOP/s  maxerr {err:.1e}  {json.dumps(c)}")


if __name__ == "__main__":
    main()
