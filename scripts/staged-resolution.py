#!/usr/bin/env python3
"""Staged-resolution denoising experiments on a Krea2 worker.

Runs a flow-Euler schedule whose steps may each use a different canvas size, through the
worker's bounded experiment advances (RAD_MANAGER_ROUTE_IMAGE_EXPERIMENT, loopback only). At a
size change the script takes the model's clean estimate from two consecutive boundaries,
resizes it in latent space, re-noises it to the next step's sigma and continues at the new size.

    scripts/staged-resolution.py run --sizes 512,512,512,2048,2048,2048,2048,2048 \
        --prompt "..." --seed 42 --out results/staged-resolution/t2.png
    scripts/staged-resolution.py time --sizes 512,768,1024,1536,2048      # per-step cost per size

The worker port is read from the manager's status (scripts/manager_client.py).
"""
import argparse
import base64
import io
import json
import re
import struct
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manager_client  # noqa: E402

ROUTE = "/admin/experiments/image"
SCHEMA = 2
MAGIC = b"RADEXP01"
OPENER = build_opener(ProxyHandler({}))


def post(port, path, body, timeout=1800):
    req = Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as response:
            return json.loads(response.read())
    except HTTPError as exc:
        raise RuntimeError(f"POST {path}: HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}") from exc


# ---------------------------------------------------------------- checkpoints and latents
def bf16_to_f32(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def parse_checkpoint(raw):
    if raw[:8] != MAGIC:
        raise RuntimeError("unexpected checkpoint encoding")
    step, seed, size = struct.unpack_from("<IQI", raw, 8)
    signature = raw[24:24 + size]
    latent = bf16_to_f32(np.frombuffer(raw, dtype="<u2", offset=24 + size))
    return step, seed, signature, latent


def forge_checkpoint(step, seed, signature, latent):
    return MAGIC + struct.pack("<IQI", step, seed, len(signature)) + signature + f32_to_bf16(latent).tobytes()


def to_planes(latent, tokens_h, tokens_w):
    """Token rows (c*4 + py*2 + px a token) to [16, 2h, 2w]."""
    x = latent.reshape(tokens_h, tokens_w, 16, 2, 2).transpose(2, 0, 3, 1, 4)
    return x.reshape(16, tokens_h * 2, tokens_w * 2)


def to_rows(planes):
    c, h, w = planes.shape
    x = planes.reshape(c, h // 2, 2, w // 2, 2).transpose(1, 3, 0, 2, 4)
    return np.ascontiguousarray(x).reshape(-1)


def resize_planes(planes, h, w, method):
    from PIL import Image
    mode = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
            "lanczos": Image.LANCZOS}[method]
    out = np.empty((planes.shape[0], h, w), dtype=np.float32)
    for c in range(planes.shape[0]):
        out[c] = np.asarray(Image.fromarray(planes[c], mode="F").resize((w, h), mode), dtype=np.float32)
    return out


# ---------------------------------------------------------------- the worker
class Worker:
    def __init__(self, port, model, loras, steps, negative=None):
        self.port, self.model, self.loras, self.steps = port, model, loras, steps
        self.assets_prefix = None       # '{"assets":"...",' of a real advanced checkpoint
        self.initial = {}               # size -> initial signature (bytes)
        self.log = []

    def job(self, action, size, prompt, seed, checkpoint=None):
        body = {"action": action, "schema_version": SCHEMA, "pinned_adapters": self.loras,
                "settings": {"model": self.model, "prompt": prompt, "seed": seed, "loras": self.loras,
                             "size": f"{size}x{size}", "steps": self.steps}}
        if checkpoint is not None:
            body["checkpoint_b64"] = base64.b64encode(checkpoint).decode()
        start = time.monotonic()
        out = post(self.port, ROUTE, body)
        out["round_trip_ms"] = (time.monotonic() - start) * 1e3
        self.log.append({"action": action, "size": size, "step": out.get("step"),
                         "lane_ms": out.get("lane_ms"), "round_trip_ms": out["round_trip_ms"]})
        return out

    def initial_signature(self, size, prompt, seed):
        if size not in self.initial:
            out = self.job("initial", size, prompt, seed)
            self.initial[size] = parse_checkpoint(base64.b64decode(out["checkpoint_b64"]))[2]
        return self.initial[size]

    def signature(self, size, prompt, seed):
        """The signature an advanced boundary of this size carries: the initial one plus the assets."""
        initial = self.initial_signature(size, prompt, seed)
        return self.assets_prefix + initial[1:]

    def learn(self, signature):
        if self.assets_prefix is None:
            match = re.match(rb'\{"assets":"(?:[^"\\]|\\.)*",', signature)
            if not match:
                raise RuntimeError("advanced checkpoint signature has no assets field")
            self.assets_prefix = match.group(0)


def sigmas_of(signature):
    return json.loads(signature)["sigmas"]


def run(worker, sizes, sigma_index, prompt, seed, method="bicubic", boost=1.0, noise_seed=None, keep=None):
    """sizes[i] is the canvas of advance i; sigma_index[i] the schedule position it starts from.
    Returns (final PNG bytes, per-advance log)."""
    worker.log = []
    rng = np.random.default_rng(seed if noise_seed is None else noise_seed)
    size = sizes[0]
    out = worker.job("initial", size, prompt, seed)
    raw = base64.b64decode(out["checkpoint_b64"])
    _, cp_seed, signature, x = parse_checkpoint(raw)
    worker.initial.setdefault(size, signature)
    sigmas = sigmas_of(signature)
    checkpoint = raw
    final = None
    for i, size in enumerate(sizes):
        k = sigma_index[i]
        out = worker.job("advance", size, prompt, seed, checkpoint)
        last = i + 1 == len(sizes)
        if last:
            final = base64.b64decode(out["preview_b64"])
            if keep is not None:
                keep.append(final)
            break
        raw = base64.b64decode(out["checkpoint_b64"])
        step, _, signature, x_next = parse_checkpoint(raw)
        worker.learn(signature)
        if keep is not None:
            keep.append(base64.b64decode(out["preview_b64"]))
        next_size, next_k = sizes[i + 1], sigma_index[i + 1]
        if next_size == size and next_k == step:
            x, checkpoint = x_next, raw
            continue
        # The clean estimate of this step: x0 = x_next - sigma_next * v.
        s0, s1 = sigmas[k], sigmas[step]
        v = (x_next - x) / (s1 - s0)
        x0 = x_next - s1 * v
        t, nt = size // 16, next_size // 16
        if nt != t:
            x0 = to_rows(resize_planes(to_planes(x0, t, t), nt * 2, nt * 2, method))
        target_sigmas = sigmas_of(worker.initial_signature(next_size, prompt, seed))
        sigma = min(1.0, target_sigmas[next_k] * boost)
        noise = rng.standard_normal(x0.shape, dtype=np.float32)
        x = ((1.0 - sigma) * x0 + sigma * noise).astype(np.float32)
        # bf16 round trip, so the next clean estimate is computed from what the worker saw.
        checkpoint = forge_checkpoint(next_k, cp_seed, worker.signature(next_size, prompt, seed), x)
        x = bf16_to_f32(f32_to_bf16(x))
        sigmas = target_sigmas
    return final, list(worker.log)


def worker_port(args):
    if args.port:
        return args.port
    client = manager_client.from_args(args)
    for w in client.get("/manager/status")["workers"]:
        if w["model"] == args.model and w["port"]:
            return w["port"]
    raise RuntimeError(f"{args.model} has no running worker; send it one request first")


def parse_sizes(text):
    sizes = [int(v) for v in text.split(",")]
    if any(s % 16 or s < 256 or s > 2048 for s in sizes):
        raise SystemExit("sizes must be multiples of 16 in 256..2048")
    return sizes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    manager_client.add_arguments(p)
    p.add_argument("command", choices=["run", "time"])
    p.add_argument("--model", default="krea2")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--sizes", required=True)
    p.add_argument("--sigma-index", default="", help="schedule position of each advance (default 0,1,2,...)")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--prompt", default="a red ceramic teapot on a white table")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--filter", default="bicubic")
    p.add_argument("--boost", type=float, default=1.0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    port = worker_port(args)
    sizes = parse_sizes(args.sizes)
    if args.command == "time":
        # Ordinary generations at two step counts: the slope is one denoising step, the rest is fixed.
        for size in sizes:
            times = {}
            for steps in (2, 2, 6):
                start = time.monotonic()
                post(port, "/v1/images/generations", {"model": args.model, "prompt": args.prompt, "seed": args.seed,
                     "size": f"{size}x{size}", "steps": steps, "loras": [], "output_format": "png"})
                times[steps] = time.monotonic() - start
            step = (times[6] - times[2]) / 4
            print(json.dumps({"size": size, "step_s": round(step, 3), "fixed_s": round(times[2] - 2 * step, 3),
                              "t2": round(times[2], 3), "t6": round(times[6], 3)}), flush=True)
        return
    index = [int(v) for v in args.sigma_index.split(",")] if args.sigma_index else list(range(len(sizes)))
    worker = Worker(port, args.model, [], args.steps)
    png, log = run(worker, sizes, index, args.prompt, args.seed, args.filter, args.boost)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_bytes(png)
    print(json.dumps({"sizes": sizes, "log": log}, indent=1))


if __name__ == "__main__":
    main()
