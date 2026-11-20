#!/usr/bin/env python3
"""Give an image container its own VAE, for `image-decode = local`.

    scripts/add-vae-decoder.py models/krea2/krea2-edit-vae.rad \
        --vae models/vae-upscale2x/Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors
    scripts/add-vae-decoder.py models/qwen-image-2.1/qwen21-quark.rad \
        --vae models/vae-qwen21/qwen_image_2.1_vae_bf16.safetensors --encoder

The VAE file is in the original Wan layout (`decoder.middle.0.residual.2.weight`, ...). Two are
known, told apart by their tensors:

  Wan 2.1 (Krea 2, Kroma)      16 latent channels; the Qwen-Image VAE, or the upscale2x finetune
                               whose head writes 12 channels (RGB at twice the size after a
                               pixel shuffle). arch/krea2 reads the decoder.
  residual, five levels        Qwen Image 2.1's 64-channel RGBA VAE. arch/qwenimage21 reads the
  (Qwen Image 2.1)             decoder and, with --encoder, the encoder for reference pictures.

The tensors are renamed to what the architecture declares, causal 3-D convolutions cut to their
last temporal tap, everything rounded to bf16, and appended to the container in place with
build/bin/rad-add (`<container>.pre-append` keeps the old header). The container must not be open
in an engine: stop its worker first.

Metadata written: `vae.decode_upscale` (2 for the upscaling decoder, else 1) for Wan 2.1; the
level multipliers and temporal flags the residual VAE's declare reads for Qwen Image 2.1.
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
GROUP_ENC, GROUP_DEC = 1100, 1200   # arch/krea2 and arch/qwenimage21: kGrpVaeEnc, kGrpVaeDec


def bf16_to_f32(words):
    return (words.astype("<u4") << 16).view("<f4")


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            a, b = t["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if t["dtype"] == "F32":
                value = np.frombuffer(raw, dtype="<f4")
            elif t["dtype"] == "BF16":
                value = bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
            else:
                raise SystemExit(f"{path}: {name} is {t['dtype']}; f32 or bf16 is expected")
            out[name] = value.reshape(t["shape"])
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


class Renamer:
    def __init__(self, src):
        self.src, self.out = src, {}

    def conv(self, dst, name):
        """A convolution as [cout, cin, k, k]: a causal 3-D one at its last temporal tap."""
        w = self.src[name + ".weight"]
        self.out[dst + ".weight"] = w[:, :, -1] if w.ndim == 5 else w
        self.out[dst + ".bias"] = self.src[name + ".bias"]

    def gamma(self, dst, name):
        self.out[dst + ".gamma"] = self.src[name + ".gamma"]

    def resblock(self, dst, name):
        self.gamma(dst + ".norm1", name + ".residual.0")
        self.conv(dst + ".conv1", name + ".residual.2")
        self.gamma(dst + ".norm2", name + ".residual.3")
        self.conv(dst + ".conv2", name + ".residual.6")
        if name + ".shortcut.weight" in self.src:
            self.conv(dst + ".conv_shortcut", name + ".shortcut")

    def middle(self, dst, name):
        self.resblock(dst + ".mid_block.resnets.0", name + ".middle.0")
        self.gamma(dst + ".mid_block.attentions.0.norm", name + ".middle.1.norm")
        self.conv(dst + ".mid_block.attentions.0.to_qkv", name + ".middle.1.to_qkv")
        self.conv(dst + ".mid_block.attentions.0.proj", name + ".middle.1.proj")
        self.resblock(dst + ".mid_block.resnets.1", name + ".middle.2")


def wan21_decoder(src):
    r = Renamer(src)
    r.conv("vae.post_quant_conv", "conv2")
    r.conv("vae.decoder.conv_in", "decoder.conv1")
    r.middle("vae.decoder", "decoder")
    # decoder.upsamples is flat: three residual blocks a level, then the level's upsampler.
    at = 0
    for level in range(4):
        for k in range(3):
            r.resblock(f"vae.decoder.up_blocks.{level}.resnets.{k}", f"decoder.upsamples.{at}")
            at += 1
        if level != 3:
            r.conv(f"vae.decoder.up_blocks.{level}.upsamplers.0.resample.1", f"decoder.upsamples.{at}.resample.1")
            at += 1
    r.gamma("vae.decoder.norm_out", "decoder.head.0")
    r.conv("vae.decoder.conv_out", "decoder.head.2")
    return r.out


def residual_decoder(src):
    r = Renamer(src)
    r.conv("vae.post_quant_conv", "conv2")
    r.conv("vae.decoder.conv_in", "decoder.conv1")
    r.middle("vae.decoder", "decoder")
    for level in range(5):
        for k in range(3):
            r.resblock(f"vae.decoder.up_blocks.{level}.resnets.{k}", f"decoder.upsamples.{level}.upsamples.{k}")
        if level != 4:
            r.conv(f"vae.decoder.up_blocks.{level}.upsampler.resample.1", f"decoder.upsamples.{level}.upsamples.3.resample.1")
    r.gamma("vae.decoder.norm_out", "decoder.head.0")
    r.conv("vae.decoder.conv_out", "decoder.head.2")
    return r.out


def residual_encoder(src):
    r = Renamer(src)
    r.conv("vae.encoder.conv_in", "encoder.conv1")
    for level in range(5):
        for k in range(2):
            r.resblock(f"vae.encoder.down_blocks.{level}.resnets.{k}", f"encoder.downsamples.{level}.downsamples.{k}")
        if level != 4:
            r.conv(f"vae.encoder.down_blocks.{level}.downsampler.resample.1", f"encoder.downsamples.{level}.downsamples.2.resample.1")
    r.middle("vae.encoder", "encoder")
    r.gamma("vae.encoder.norm_out", "encoder.head.0")
    r.conv("vae.encoder.conv_out", "encoder.head.2")
    r.conv("vae.quant_conv", "conv1")
    return r.out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("container")
    p.add_argument("--vae", required=True)
    p.add_argument("--encoder", action="store_true", help="also add the encoder (Qwen Image 2.1: reference pictures)")
    p.add_argument("--rad-add", default=str(ROOT / "build/bin/rad-add"))
    args = p.parse_args()
    src = read_safetensors(args.vae)
    residual = "decoder.upsamples.0.upsamples.0.residual.2.weight" in src
    parts, meta = [], {}
    if residual:
        parts.append((residual_decoder(src), GROUP_DEC))
        if args.encoder:
            parts.append((residual_encoder(src), GROUP_ENC))
        # The level widths and which resamplers also resample time, read off the tensors.
        base = src["encoder.conv1.weight"].shape[0]
        widths = [src[f"encoder.downsamples.{i}.downsamples.1.residual.6.weight"].shape[0] for i in range(5)]
        if any(w % base for w in widths):
            raise SystemExit(f"{args.vae}: the encoder's level widths are not multiples of its base")
        meta["vae.base_dim"] = str(base)
        meta["vae.decoder_base_dim"] = str(src["decoder.head.0.gamma"].shape[0])
        meta["vae.dim_mult"] = " ".join(str(w // base) for w in widths)
        meta["vae.temperal_downsample"] = " ".join(
            "1" if f"encoder.downsamples.{i}.downsamples.2.time_conv.weight" in src else "0" for i in range(4))
        meta["vae.num_res_blocks"] = "2"
        meta["vae.in_channels"] = str(src["encoder.conv1.weight"].shape[1])
    else:
        if args.encoder:
            raise SystemExit("--encoder: arch/krea2 has no VAE encoder; its references are encoded remotely")
        decoder = wan21_decoder(src)
        head = decoder["vae.decoder.conv_out.weight"].shape[0]
        if head not in (3, 12):
            raise SystemExit(f"{args.vae}: the decoder's head writes {head} channels; 3 or 12 are known")
        parts.append((decoder, GROUP_DEC))
        meta["vae.decode_upscale"] = "2" if head == 12 else "1"
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [args.rad_add, args.container]
        for i, (tensors, group) in enumerate(parts):
            path = str(Path(tmp) / f"vae-{i}.safetensors")
            write_safetensors(path, tensors)
            cmd += ["--add", path, "--layer", str(group)]
        for key, value in meta.items():
            cmd += ["--set", f"{key}={value}"]
        sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
