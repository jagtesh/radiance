#!/usr/bin/env python3
"""Install a checksum-pinned router and Python runtime; never start a service."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock = json.loads((ROOT / "deploy/llama-swap/upstream.json").read_text())
    runtime = ROOT / "build/llama-swap"
    runtime.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / lock["asset"]
        with urllib.request.urlopen(lock["url"], timeout=120) as response:
            archive.write_bytes(response.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != lock["sha256"]:
            raise ValueError("upstream archive checksum mismatch")
        with tarfile.open(archive) as bundle:
            member = next(m for m in bundle.getmembers() if Path(m.name).name == "llama-swap")
            if not member.isfile():
                raise ValueError("release executable is not a regular file")
            target = runtime / "llama-swap.next"
            target.write_bytes(bundle.extractfile(member).read())
            target.chmod(0o755)
            target.replace(runtime / "llama-swap")
    subprocess.run(["uv", "venv", "--allow-existing", str(runtime / "venv")], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(runtime / "venv/bin/python"),
                    "-r", str(ROOT / "inference_service/requirements.lock")], check=True)
    subprocess.run([str(runtime / "llama-swap"), "-version"], check=True)
    subprocess.run([str(runtime / "llama-swap"), "-config", str(ROOT / "deploy/llama-swap/config.yaml"),
                    "-validate"], check=True)
    print("Installed and validated. No services started or restarted.")


if __name__ == "__main__":
    main()
