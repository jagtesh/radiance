"""Shared timing for the TileLang-vs-libr4d comparison.

Timing follows libr4d's r4d_selftest perf modes: launch `iters` times with no host sync between,
sync once, divide. Weights rotate through `copies` identical copies (more than 256 MiB) so a
weight-streaming kernel reads cold memory, and the data patterns are bf16_perf's.
"""
import time
import torch

DEV = "cuda"


def busy():
    import glob
    for p in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        return int(open(p).read())
    return -1


def time_us(fn, iters, warm=None):
    """fn(i) launches once. Mean microseconds a launch."""
    warm = iters if warm is None else warm
    for i in range(warm):
        fn(i)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(iters):
        fn(i)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def best_of(fn, iters, reps=5):
    return min(time_us(fn, iters) for _ in range(reps))


def bf16_weights(N, K, min_bytes=256 << 20):
    """bf16_perf's weight pattern, `copies` times: w[i] = ((i % 17) - 8) / 8."""
    wbytes = N * K * 2
    copies = max(2, min_bytes // wbytes + 1)
    i = torch.arange(N * K, device=DEV)
    w = (((i % 17) - 8).float() * 0.125).to(torch.bfloat16).reshape(N, K)
    return w.unsqueeze(0).repeat(copies, 1, 1).contiguous(), copies


def bf16_acts(M, K):
    """bf16_perf's activation pattern: a[i] = ((i % 13) - 6) / 4."""
    i = torch.arange(M * K, device=DEV)
    return (((i % 13) - 6).float() * 0.25).to(torch.bfloat16).reshape(M, K)
