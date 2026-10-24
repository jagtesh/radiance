#!/usr/bin/env python3
"""Sequential, real inference smoke tests; never restart the live router.

Run with /code/ComfyUI/.venv/bin/python (aiohttp and Pillow required).
Outputs and full service logs are retained under build/pytorch-validation.
"""
import argparse
import asyncio
import base64
import importlib
import io
import json
from pathlib import Path
import socket
import sys
import time

from aiohttp import ClientSession, ClientTimeout, FormData, ClientError
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_service.config import load


async def run_one(session, path, folder, args):
    config = load(path)
    if not config.get("enabled", True):
        return {"profile": path.name, "model": config["id"], "status": "disabled",
                "reason": config.get("disabled_reason", "disabled in profile")}
    module = importlib.import_module(config["workflow"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    report = {"profile": path.name, "model": config["id"], "status": "failed"}
    log = (folder / f"{config['id']}.log").open("wb")
    started = time.monotonic()
    process = await asyncio.create_subprocess_exec(
        str(ROOT / "build/llama-swap/venv/bin/python"), "-m", "inference_service",
        "--config", str(path), "--port", str(port), cwd=ROOT, stdout=log, stderr=log)
    try:
        async with asyncio.timeout(config["worker"]["startup_timeout"] + 10):
            while True:
                if process.returncode is not None:
                    raise RuntimeError(f"service exited {process.returncode}; see log")
                try:
                    async with session.get(base + "/health") as r:
                        if r.status == 200:
                            break
                except ClientError:
                    pass
                await asyncio.sleep(0.25)
        report["load_seconds"] = round(time.monotonic() - started, 3)
        body = {"model": config["id"], "prompt": args.prompt, "seed": 42}
        is_video = getattr(module, "OUTPUT_KIND", None) == "video"
        if args.fast and not is_video and getattr(module, "SUPPORTS_STEPS", True):
            body["steps"] = 1
        if args.seconds is not None and getattr(module, "OUTPUT_KIND", None) == "video":
            body["seconds"] = args.seconds
        if args.size is not None:
            body["size"] = args.size
        body.update(args.extra)
        is_edit = getattr(module, "INPUT_KIND", None) == "image"
        is_video = getattr(module, "OUTPUT_KIND", None) == "video"
        endpoint = "/v1/videos" if is_video else "/v1/images/edits" if is_edit else "/v1/images/generations"
        if is_edit:
            image = Image.new("RGB", (512, 512), "beige")
            # A real image fixture for camera/body workflows can be supplied explicitly.
            buffer = io.BytesIO()
            image.save(buffer, "PNG")
            data = args.image.read_bytes() if args.image else buffer.getvalue()
            form = FormData()
            for key, value in body.items():
                form.add_field(key, str(value))
            form.add_field("image", data, filename="input.png", content_type="image/png")
            response = await session.post(base + endpoint, data=form)
        else:
            response = await session.post(base + endpoint, json=body)
        async with response:
            result = await response.json()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {result}")
        data = base64.b64decode(result["data"][0]["b64_json"], validate=True)
        suffix = ".mp4" if is_video else ".png"
        output = folder / (config["id"] + suffix)
        output.write_bytes(data)
        if not is_video:
            with Image.open(output) as image:
                report["dimensions"] = list(image.size)
                image.verify()
        else:
            import av
            with av.open(str(output)) as container:
                video = container.streams.video[0]
                report["dimensions"] = [video.width, video.height]
                report["decoded_frames"] = sum(1 for _ in container.decode(video))
                report["audio_streams"] = len(container.streams.audio)
                if report["decoded_frames"] < 1:
                    raise RuntimeError("No decodable video frames")
        report.update(status="passed", bytes=len(data), output=output.name,
                      total_seconds=round(time.monotonic() - started, 3),
                      overrides={k: v for k, v in body.items() if k in ("steps", "size", "seconds", "fps", "expand_prompt", "darkbrush", "yaw", "elevation", "distance")})
    except Exception as exc:
        report.update(error=str(exc), total_seconds=round(time.monotonic() - started, 3))
    finally:
        if process.returncode is None:
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), 30)
        except TimeoutError:
            process.kill()
            await process.wait()
        log.close()
    return report


async def main(args):
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    reports = []
    async with ClientSession(timeout=ClientTimeout(total=3600)) as session:
        for name in args.profiles:
            # Do not silently contend with a live router-owned backend.
            async with session.get("http://127.0.0.1:8000/running",
                                   headers={"Authorization": "Bearer local"}) as r:
                r.raise_for_status()
                if (await r.json()).get("running"):
                    raise RuntimeError("Unload router-owned GPU backends before isolated validation")
            path = ROOT / "deploy/llama-swap/profiles" / f"pytorch-{name}.json"
            report = await run_one(session, path, folder, args)
            reports.append(report)
            (folder / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
            print(json.dumps(report), flush=True)
    return int(any(r["status"] != "passed" for r in reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", help="pytorch-<name>.json profile names")
    parser.add_argument("--output", type=Path, default=ROOT / "build/pytorch-validation" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    parser.add_argument("--fast", action="store_true", help="one-step wiring check, not default workflow validation")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--size")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default="A blue ceramic cup on a wooden table beside a window, soft natural light, realistic photograph.")
    parser.add_argument("--extra", type=json.loads, default={}, help="extra API request fields for optional-path checks")
    raise SystemExit(asyncio.run(main(parser.parse_args())))
