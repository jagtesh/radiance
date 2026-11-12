#!/usr/bin/env python3
"""Build and validate the configured router; never start a service."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true', help='update to the latest configured upstream branch')
    args = parser.parse_args()
    runtime = ROOT / "runtime/llama-swap"
    runtime.mkdir(parents=True, exist_ok=True)
    build = [sys.executable, str(ROOT / 'scripts/build-llama-swap.py'), '--install']
    if args.refresh:
        build.append('--refresh')
    subprocess.run(build, check=True)
    subprocess.run([str(runtime / "llama-swap"), "-version"], check=True)
    subprocess.run([str(runtime / "llama-swap"), "-config", str(ROOT / "deploy/llama-swap/config.yaml"),
                    "-validate"], check=True)
    print("Installed and validated. No services started or restarted.")


if __name__ == "__main__":
    main()
