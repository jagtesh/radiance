#!/usr/bin/env python3
"""Validate real inference through llama-swap; save portable media and evidence.

Run with /code/ComfyUI/.venv/bin/python for YAML, PNG and MP4 verification.
"""
import argparse
import base64
import importlib
import json
from pathlib import Path
import shlex
import sys
import time
import urllib.error
import urllib.request
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_service.config import load


def multipart(fields, image):
    boundary = "smoke-" + uuid.uuid4().hex
    parts = []
    for key, value in fields.items():
        value = json.dumps(value) if isinstance(value, bool) else str(value)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="input.png"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(),
              image.read_bytes(), f'\r\n--{boundary}--\r\n'.encode()]
    return b"".join(parts), "multipart/form-data; boundary=" + boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--config", type=Path, default=ROOT / "deploy/llama-swap/config.yaml")
    parser.add_argument("--models", default="comfy-flux2,comfy-qwen-image,comfy-qwen-edit,comfy-krea2,comfy-kroma,comfy-moss,radiance-swift")
    parser.add_argument("--fast", action="store_true", help="one image step; wiring check only")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default="A blue ceramic cup on a plain white table, studio photograph.")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--extra", type=json.loads, default={})
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    config = yaml.safe_load(args.config.read_text())
    key = config["apiKeys"][0]
    output = args.output or ROOT / "build/llama-swap/smoke" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output.mkdir(parents=True, exist_ok=True)
    aliases = {alias: name for name, spec in config["models"].items() for alias in spec.get("aliases", [])}
    results = []
    last_image = args.image
    for model in args.models.split(","):
        canonical = aliases.get(model, model)
        spec = config["models"][canonical]
        command = shlex.split(spec["cmd"])
        profile = load(command[command.index("--config") + 1])
        native = profile["kind"] == "radiance"
        module = importlib.import_module(profile["workflow"]) if profile["kind"] == "pytorch" else None
        is_video = module is not None and getattr(module, "OUTPUT_KIND", None) == "video"
        is_edit = (module is not None and getattr(module, "INPUT_KIND", None) == "image") or canonical == "comfy-qwen-edit"
        for iteration in range(args.repeat):
            headers = {"Authorization": "Bearer " + key}
            body = {"model": model, "prompt": args.prompt, "seed": 42}
            if native:
                body = {"model": model, "messages": [{"role": "user", "content": "Reply with the word OK."}],
                        "max_tokens": 32, "temperature": 0}
                endpoint = "/v1/chat/completions"
            else:
                endpoint = f"/upstream/{canonical}/v1/videos" if is_video else "/v1/images/edits" if is_edit else "/v1/images/generations"
                if args.fast and not is_video and getattr(module, "SUPPORTS_STEPS", True):
                    body["steps"] = 1
                if args.seconds is not None and is_video:
                    body["seconds"] = args.seconds
                body.update(args.extra)
            if is_edit:
                if last_image is None:
                    raise ValueError("An edit/camera/upscale needs --image or a preceding image generation")
                payload, headers["Content-Type"] = multipart(body, last_image)
            else:
                payload = json.dumps(body).encode()
                headers["Content-Type"] = "application/json"
            started = time.monotonic()
            print("Starting", model, iteration + 1, flush=True)
            record = {"model": model, "canonical": canonical, "iteration": iteration + 1}
            try:
                req = urllib.request.Request(args.base + endpoint, data=payload, headers=headers)
                with urllib.request.urlopen(req, timeout=4200) as response:
                    result = json.load(response)
                if native:
                    record.update(choices=result.get("choices"), usage=result.get("usage"))
                else:
                    data = base64.b64decode(result["data"][0]["b64_json"], validate=True)
                    suffix = ".mp4" if is_video else ".png"
                    path = output / (model + (f"-{iteration + 1}" if args.repeat > 1 else "") + suffix)
                    path.write_bytes(data)
                    if is_video:
                        import av
                        with av.open(str(path)) as container:
                            video = container.streams.video[0]
                            record.update(dimensions=[video.width, video.height],
                                decoded_frames=sum(1 for _ in container.decode(video)), audio_streams=len(container.streams.audio))
                            if record["decoded_frames"] < 1:
                                raise ValueError("No decodable video frames")
                    else:
                        from PIL import Image
                        with Image.open(path) as image:
                            record.update(dimensions=list(image.size), mode=image.mode)
                            image.verify()
                        last_image = path
                    record.update(media_bytes=len(data), output=path.name,
                                  response_model=result.get("model"), overrides={k: v for k, v in body.items() if k in ("steps", "seconds", "expand_prompt", "darkbrush", "yaw", "elevation", "distance")})
                record.update(ok=True, elapsed_seconds=round(time.monotonic() - started, 3))
            except urllib.error.HTTPError as exc:
                record.update(ok=False, status=exc.code, body=exc.read().decode()[:4000])
            except Exception as exc:
                record.update(ok=False, error=str(exc))
            results.append(record)
            (output / "results.json").write_text(json.dumps({"fast": args.fast, "results": results}, indent=2) + "\n")
            print(json.dumps(record), flush=True)
            if not record["ok"]:
                raise SystemExit(1)
    print("Evidence:", output)


if __name__ == "__main__":
    main()
