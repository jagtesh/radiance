#!/usr/bin/env python3
"""Give a Krea 2 / Kroma container its own VAE decoder, for `image-decode = local`.

    scripts/add-vae-decoder.py models/krea2/krea2-edit.rad \
        --vae models/vae-upscale2x/Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors

The VAE file is a Wan 2.1 VAE in its original layout (`decoder.middle.0.residual.2.weight`, ...):
the Qwen-Image VAE, or the upscale2x finetune whose head writes 12 channels (RGB at twice the size
after a pixel shuffle). The decoder's tensors are renamed to what arch/krea2 declares, its causal
3-D convolutions cut to their last temporal tap, everything rounded to bf16, and appended to the
container in place with build/bin/rad-add (`<container>.pre-append` keeps the old header). The
container must not be open in an engine: stop its worker first.

`vae.decode_upscale` is written into the container's metadata: 2 for the upscaling decoder, else 1.
"""
import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUP = 1200   # arch/krea2: kGrpVaeDec


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            if t["dtype"] != "F32":
                raise SystemExit(f"{path}: {name} is {t['dtype']}; an f32 VAE is expected")
            a, b = t["data_offsets"]
            f.seek(base + a)
            out[name] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(t["shape"])
    return out


def to_bf16(values):
    bits = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def write_safetensors(path, tensors):
    header, blobs, at = {}, [], 0
    for name, value in tensors.items():
        raw = to_bf16(value).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(value.shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for raw in blobs:
            f.write(raw)


def conv(src, weight_name):
    """A convolution's weight as [cout, cin, k, k]: a causal 3-D one at its last temporal tap."""
    w = src[weight_name]
    return w[:, :, -1] if w.ndim == 5 else w


def decoder_tensors(src):
    out = {}

    def put_conv(dst, name):
        out[dst + ".weight"] = conv(src, name + ".weight")
        out[dst + ".bias"] = src[name + ".bias"]

    def put_resblock(dst, name):
        out[dst + ".norm1.gamma"] = src[name + ".residual.0.gamma"]
        put_conv(dst + ".conv1", name + ".residual.2")
        out[dst + ".norm2.gamma"] = src[name + ".residual.3.gamma"]
        put_conv(dst + ".conv2", name + ".residual.6")
        if name + ".shortcut.weight" in src:
            put_conv(dst + ".conv_shortcut", name + ".shortcut")

    put_conv("vae.post_quant_conv", "conv2")
    put_conv("vae.decoder.conv_in", "decoder.conv1")
    put_resblock("vae.decoder.mid_block.resnets.0", "decoder.middle.0")
    out["vae.decoder.mid_block.attentions.0.norm.gamma"] = src["decoder.middle.1.norm.gamma"]
    put_conv("vae.decoder.mid_block.attentions.0.to_qkv", "decoder.middle.1.to_qkv")
    put_conv("vae.decoder.mid_block.attentions.0.proj", "decoder.middle.1.proj")
    put_resblock("vae.decoder.mid_block.resnets.1", "decoder.middle.2")
    # decoder.upsamples is flat: three residual blocks a level, then the level's upsampler.
    at = 0
    for level in range(4):
        for r in range(3):
            put_resblock(f"vae.decoder.up_blocks.{level}.resnets.{r}", f"decoder.upsamples.{at}")
            at += 1
        if level != 3:
            put_conv(f"vae.decoder.up_blocks.{level}.upsamplers.0.resample.1", f"decoder.upsamples.{at}.resample.1")
            at += 1
    out["vae.decoder.norm_out.gamma"] = src["decoder.head.0.gamma"]
    put_conv("vae.decoder.conv_out", "decoder.head.2")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("container")
    p.add_argument("--vae", required=True)
    p.add_argument("--rad-add", default=str(ROOT / "build/bin/rad-add"))
    p.add_argument("--keep", default="", help="also keep the renamed decoder as this safetensors file")
    args = p.parse_args()
    tensors = decoder_tensors(read_safetensors(args.vae))
    head = tensors["vae.decoder.conv_out.weight"].shape[0]
    if head not in (3, 12):
        raise SystemExit(f"{args.vae}: the decoder's head writes {head} channels; 3 or 12 are known")
    with tempfile.TemporaryDirectory() as tmp:
        path = args.keep or str(Path(tmp) / "vae-decoder.safetensors")
        write_safetensors(path, tensors)
        cmd = [args.rad_add, args.container, "--add", path, "--layer", str(GROUP),
               "--set", f"vae.decode_upscale={2 if head == 12 else 1}"]
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
