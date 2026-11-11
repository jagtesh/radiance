#!/usr/bin/env python3
"""Stage metadata and a symlink for the deployed Qwen Image 2.1 Quark checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


# The exact deployed export. The digest covers the safetensors header only.
ARTIFACT_BYTES = 3979458224
HEADER_BYTES = 87720
HEADER_SHA256 = "cf251be7c36bde91c9a4d57e4e6d499cc2a478f8189a1ee7fbe71efaa37aecc5"

# ComfyUI 775bf4c1d8106d56752689afd283c5b13dbbab60, comfy/latent_formats.py, QwenImage21.
LATENTS_MEAN = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]
LATENTS_STD = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0785, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]


def read_header(source):
    with source.open("rb") as file:
        if file.seek(0, 2) != ARTIFACT_BYTES:
            raise ValueError("checkpoint size differs from the deployed Quark artifact")
        file.seek(0)
        if file.read(8) != struct.pack("<Q", HEADER_BYTES):
            raise ValueError("checkpoint header size differs from the deployed Quark artifact")
        header = file.read(HEADER_BYTES)
    if hashlib.sha256(header).hexdigest() != HEADER_SHA256:
        raise ValueError("checkpoint header SHA256 differs from the deployed Quark artifact")
    return json.loads(header)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def stage(source, directory):
    header = read_header(source)
    source_meta = header.pop("__metadata__")
    directory.mkdir()
    transformer = directory / "transformer"
    transformer.mkdir()
    (transformer / "diffusion_pytorch_model.safetensors").symlink_to(source)
    write_json(directory / "model_index.json", {
        "_class_name": "QwenImage21Pipeline",
        "external_auxiliary": True,
    })
    write_json(directory / "radiance.json", {"text": "none"})
    # The pipeline's typed fields describe its external Qwen3-VL-8B conditioner.
    # Source: installed comfy/text_encoders/llama.py, Qwen3VL_8BConfig and base class.
    text_encoder = directory / "text_encoder"
    text_encoder.mkdir()
    write_json(text_encoder / "config.json", {
        "model_type": "qwen3_vl",
        "_name_or_path": "Qwen Image 2.1 Quark MXFP4",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000,
    })
    write_json(text_encoder / "model.safetensors.index.json", {"weight_map": {}})
    # open_diffusers prefixes the original names and this config with "transformer.".
    # Dimensions match the pinned header. RoPE, epsilon and causal/patch behavior
    # follow the deployed comfy/ldm/qwen_image21/model.py implementation.
    write_json(transformer / "config.json", {
        "patch_size": 1,
        "causal_condition": True,
        "num_layers": 32,
        "attention_head_dim": 128,
        "num_attention_heads": 32,
        "mlp_ratio": 3,
        "in_channels": 64,
        "context_in_dim": 4096,
        "axes_dims_rope": [16, 56, 56],
        "eps": 1e-6,
        "fused_mlp": True,
    })
    write_json(directory / "vae.json", {
        "is_residual": True,
        "z_dim": 64,
        "out_channels": 4,
        "latents_mean": LATENTS_MEAN,
        "latents_std": LATENTS_STD,
    })
    return {
        "source": str(source),
        "file_bytes": ARTIFACT_BYTES,
        "header_bytes": HEADER_BYTES,
        "header_sha256": HEADER_SHA256,
        "source_repo": source_meta["source_repo"],
        "source_revision": source_meta["source_revision"],
        "tensor_entries": len(header),
        "stage": str(directory),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path, help="new metadata directory")
    args = parser.parse_args()
    try:
        receipt = stage(args.checkpoint.resolve(strict=True), args.directory.absolute())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
