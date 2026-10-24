#!/usr/bin/env python3
"""Run actual GPU inference through the unified API and save portable results."""
import argparse
import base64
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--config", type=Path, default=ROOT / "deploy/llama-swap/config.yaml")
    parser.add_argument("--models", default="comfy-flux2,comfy-qwen-image,comfy-qwen-edit,comfy-krea2,comfy-kroma,comfy-moss,radiance-swift")
    parser.add_argument("--fast", action="store_true", help="one image step; validates wiring, not default workflow quality")
    args = parser.parse_args()
    # Read the configured API key without printing it or copying it into evidence.
    # The generated deployment config uses this simple YAML list form.
    lines = args.config.read_text().splitlines()
    key = lines[lines.index("apiKeys:") + 1].strip().removeprefix("- ").strip("\"'")
    output = ROOT / "build/llama-swap/smoke" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output.mkdir(parents=True)
    results = []
    for model in args.models.split(","):
        headers = {"Authorization": "Bearer " + key}
        if model == "radiance-swift":
            body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Reply with the word OK."}],
                               "max_tokens": 32, "temperature": 0}).encode()
            headers["Content-Type"] = "application/json"
            endpoint = "/v1/chat/completions"
        elif model == "comfy-qwen-edit":
            image = output / "comfy-qwen-image.png"
            if not image.exists():
                raise ValueError("Run comfy-qwen-image in the same smoke run before editing")
            boundary = "smoke-" + uuid.uuid4().hex
            fields = {"model": model, "prompt": "Make the ceramic cup green; preserve the scene.", "seed": "42"}
            if args.fast:
                fields["steps"] = "1"
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                     for k, v in fields.items()]
            parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="input.png"\r\nContent-Type: image/png\r\n\r\n'.encode(),
                      image.read_bytes(), f'\r\n--{boundary}--\r\n'.encode()]
            body = b"".join(parts)
            headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
            endpoint = "/v1/images/edits"
        else:
            request = {"model": model, "prompt": "A blue ceramic cup on a plain white table, studio photograph.", "seed": 42}
            if args.fast:
                request["steps"] = 1
            body = json.dumps(request).encode()
            headers["Content-Type"] = "application/json"
            endpoint = "/v1/images/generations"
        started = time.monotonic()
        print("Starting", model, flush=True)
        req = urllib.request.Request(args.base + endpoint, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=1200) as response:
                result = json.load(response)
            if model.startswith("comfy-"):
                media = base64.b64decode(result["data"][0]["b64_json"], validate=True)
                (output / (model + ".png")).write_bytes(media)
                details = {"image_bytes": len(media)}
            else:
                details = {"choices": result.get("choices"), "usage": result.get("usage")}
            record = {"model": model, "ok": True, "elapsed_seconds": round(time.monotonic() - started, 3), **details}
        except urllib.error.HTTPError as exc:
            record = {"model": model, "ok": False, "status": exc.code, "body": exc.read().decode()[:4000]}
        results.append(record)
        (output / "results.json").write_text(json.dumps({"fast": args.fast, "results": results}, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        if not record["ok"]:
            raise SystemExit(1)
    print("Evidence:", output)


if __name__ == "__main__":
    main()
