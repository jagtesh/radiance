#!/usr/bin/env python3
"""Stage metadata and a symlink for an installed Krea or Kroma checkpoint (Quark MXFP4, or the
bf16 single file the Quark one was quantised from)."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


# Identity covers the exact installed file length and safetensors header.
ARTIFACTS = {
    "krea2-edit": (
        "Krea 2 Turbo Quark MXFP4", 8178420456, 115120,
        "db7e21ee9e123e579281ca71c7a16cfd755cac5d56a30d615b0b4d045231648a",
    ),
    "kroma-enhance": (
        "Kroma 0.3 Turbo Quark MXFP4", 7535277848, 115320,
        "3dd066a339dcab26aaaf548585ff4664972c4ce67052a90e37aac94f00323b5e",
    ),
    "kroma-031": (
        "Kroma 0.3.1 Turbo Quark MXFP4", 8178420744, 115408,
        "4670ee5b42aed84810e90315a93af2693cdeab7af4fd5968bcb59c39b08083cd",
    ),
}

# The bf16 DiT the krea2-edit Quark artifact was quantised from (Comfy-Org/Krea-2,
# diffusion_models/krea2_turbo_bf16.safetensors): its header carries no provenance, so it is
# recorded here, the revision and the file's SHA256 as the Quark artifact's metadata names them.
ARTIFACTS["krea2-turbo-bf16"] = (
    "Krea 2 Turbo", 26283332608, 43720,
    "8c939071f7077400ada8b47d059de0fc3f55cbeb869cf1516aa3f293e161d222",
)
PROVENANCE = {
    "krea2-turbo-bf16": {
        "source_repo": "Comfy-Org/Krea-2",
        "source_revision": "1171f4dc7e325bf3734586942e737872506c73e1",
        "source_sha256": "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3",
    },
}
# Routes that stage as krea2-edit: the identity edit's process and defaults.
EDIT_ROUTES = ("krea2-edit", "krea2-turbo-bf16")

ARTIFACTS["kreation"] = ARTIFACTS["krea2-edit"]
ARTIFACTS["kreation-full"] = ARTIFACTS["krea2-edit"]
ARTIFACTS["kroma"] = ARTIFACTS["kroma-enhance"]

def read_header(source, route):
    _, artifact_bytes, header_bytes, header_sha = ARTIFACTS[route]
    with source.open("rb") as file:
        if file.seek(0, 2) != artifact_bytes:
            raise ValueError(f"checkpoint size differs from the installed {route} artifact")
        file.seek(0)
        if file.read(8) != struct.pack("<Q", header_bytes):
            raise ValueError(f"checkpoint header size differs from the installed {route} artifact")
        header = file.read(header_bytes)
    if hashlib.sha256(header).hexdigest() != header_sha:
        raise ValueError(f"checkpoint header SHA256 differs from the installed {route} artifact")
    return json.loads(header)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def stage(source, directory, route):
    header = read_header(source, route)
    source_meta = header.pop("__metadata__", None) or PROVENANCE[route]
    name, artifact_bytes, header_bytes, header_sha = ARTIFACTS[route]
    directory.mkdir()
    transformer = directory / "transformer"
    transformer.mkdir()
    (transformer / "diffusion_pytorch_model.safetensors").symlink_to(source)
    write_json(directory / "model_index.json", {
        "_class_name": "Krea2Pipeline",
        "external_auxiliary": True,
        "is_distilled": True,
        "identity_edit": route in EDIT_ROUTES,
        "kroma_enhance": route == "kroma-enhance",
        "default_steps": 12 if route in ("kroma", "kroma-enhance") else 10 if route in EDIT_ROUTES else 8,
        "default_width": 768 if route == "kreation" else 848 if route in EDIT_ROUTES else 1024,
        "default_height": 768 if route == "kreation" else 1264 if route in EDIT_ROUTES else 1024,
    })
    write_json(directory / "radiance.json", {"text": "none"})
    text_encoder = directory / "text_encoder"
    text_encoder.mkdir()
    # ComfyUI 775bf4c1d8106d56752689afd283c5b13dbbab60, Qwen3VL_4BConfig.
    write_json(text_encoder / "config.json", {
        "model_type": "qwen3_vl",
        "_name_or_path": name,
        "hidden_size": 2560,
        "intermediate_size": 9728,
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
    # Geometry checked against all three pinned headers. Rotary and normalization
    # settings follow comfy/ldm/krea2/model.py in the same ComfyUI revision.
    write_json(transformer / "config.json", {
        "comfy_source": True,
        "num_layers": 28,
        "attention_head_dim": 128,
        "num_attention_heads": 48,
        "num_key_value_heads": 12,
        "intermediate_size": 16384,
        "in_channels": 64,
        "timestep_embed_dim": 256,
        "axes_dims_rope": [32, 48, 48],
        "rope_theta": 1000,
        "norm_eps": 1e-5,
        "num_text_layers": 12,
        "text_hidden_dim": 2560,
        "text_num_attention_heads": 20,
        "text_num_key_value_heads": 20,
        "text_intermediate_size": 6912,
        "num_layerwise_text_blocks": 2,
        "num_refiner_text_blocks": 2,
    })
    # Wan21 in comfy/latent_formats.py, also used by the native edit/enhance drivers.
    write_json(directory / "vae.json", {
        "z_dim": 16,
        "latents_mean": [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ],
        "latents_std": [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
        ],
    })
    identity = {
        "route": route,
        "file_bytes": artifact_bytes,
        "header_bytes": header_bytes,
        "header_sha256": header_sha,
        "source_repo": source_meta["source_repo"],
        "source_revision": source_meta["source_revision"],
        "source_sha256": source_meta["source_sha256"],
    }
    if "quark_revision" in source_meta:
        identity["quark_revision"] = source_meta["quark_revision"]
    write_json(directory / "checkpoint.json", identity)
    return dict(identity, source=str(source), tensor_entries=len(header), stage=str(directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ARTIFACTS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path, help="new metadata directory")
    args = parser.parse_args()
    try:
        receipt = stage(args.checkpoint.resolve(strict=True), args.directory.absolute(), args.route)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
