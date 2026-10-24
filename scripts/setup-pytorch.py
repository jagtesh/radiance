#!/usr/bin/env python3
"""Install optional inference-only dependencies; never start/restart services."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true", help="install pinned MoGe/geometry/render dependencies")
    parser.add_argument("--python", default="/code/ComfyUI/.venv/bin/python", help="existing ROCm worker interpreter")
    args = parser.parse_args()
    if not args.camera:
        parser.error("choose --camera; ordinary model engines reuse the installed ROCm environment")
    target = ROOT / "build/pytorch-deps"
    subprocess.run(["uv", "pip", "install", "--python", args.python, "--target", str(target),
        "--no-deps", "-r", str(ROOT / "inference_service/requirements-camera.lock")], check=True)
    environment = {**os.environ, "PYTHONPATH": str(target)}
    subprocess.run([args.python, "-c", "from moge.model.v2 import MoGeModel; import pyrender,timm,cv2,roma,omegaconf; print('Camera inference dependencies OK')"],
                   env=environment, check=True)


if __name__ == "__main__":
    main()
