#!/usr/bin/env python3
"""Bounded intact-engine loader/startup probe; never an inference benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara"
EXPECTED = "8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["help", "check", "no-weights"], default="check")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--model", type=Path, default=Path("/tmp/nonexistent-mc.mcapy"))
    parser.add_argument("--isolated-copy", action="store_true",
                        help="Byte-identical ELF copy under /tmp so engine caches stay isolated")
    args = parser.parse_args()
    assert sha(ENGINE) == EXPECTED
    runtime = args.runtime.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{runtime}:/opt/rocm/core-10.0/lib"
    env["XDG_CACHE_HOME"] = str(out / "cache")
    env["ZLUDA_LOG_ENABLE"] = "true"
    env["ZLUDA_LOG_DIR"] = str(out / "zluda-log")
    # hetGPU otherwise reports success for some unimplemented entry points.
    env["HETGPU_STRICT"] = "1"
    if args.audit:
        env["LD_AUDIT"] = str(args.audit.resolve())
    else:
        env.pop("LD_AUDIT", None)
    executable = ENGINE
    if args.isolated_copy:
        runroot = Path("/tmp/mc-unchanged-translators/runroots") / out.name
        runroot.mkdir(parents=True, exist_ok=True)
        executable = runroot / "megacapybara"
        shutil.copy2(ENGINE, executable)
        shutil.copy2(ENGINE.parent / "settings.json", runroot / "settings.json")
        assert sha(executable) == EXPECTED
    command = [str(executable)]
    if args.mode == "help":
        command += ["--help"]
    else:
        command += ["--no-weights", "--model", str(args.model.resolve()),
                    "--no-vision", "--no-speculation", "--max-context", "1024",
                    "--max-concurrency", "1", "--ram-tier-gb", "0",
                    "--disk-tier-gb", "0", "--vram-check-minutes", "0",
                    "--host", "127.0.0.1", "--port", "18948", "--no-tui"]
        if args.mode == "check":
            command += ["--check"]
    receipt = {"engine": str(ENGINE), "engine_sha256_before": EXPECTED,
               "runtime": str(runtime), "identity_audit": str(args.audit) if args.audit else None,
               "binary_modified": False, "actual_inference": False,
               "command": command, "environment_overrides": {k: env[k] for k in
               ["LD_LIBRARY_PATH", "XDG_CACHE_HOME", "ZLUDA_LOG_ENABLE", "ZLUDA_LOG_DIR", "HETGPU_STRICT"]},
               "timeout_seconds": args.timeout}
    if args.model.exists() and args.mode != "help":
        receipt["model_input"] = {"path": str(args.model.resolve()),
                                  "bytes": args.model.stat().st_size,
                                  "allocated_bytes": args.model.stat().st_blocks * 512}
        with args.model.open("rb") as model:
            receipt["model_input"]["first_mib_sha256"] = hashlib.sha256(model.read(1024 * 1024)).hexdigest()
    if args.audit:
        receipt["environment_overrides"]["LD_AUDIT"] = env["LD_AUDIT"]
        receipt["identity_audit_sha256"] = sha(args.audit.resolve())
    for name in ["libnvcuda.so", "libcuda.so.1"]:
        if (runtime / name).exists():
            receipt[name + "_sha256"] = sha(runtime / name)
    with open("/tmp/radiance-gpu-experiments.lock", "a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        with (out / "stdout.log").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
            child = subprocess.Popen(command, cwd=out, env=env, stdout=stdout, stderr=stderr,
                                     start_new_session=True)
            try:
                child.wait(timeout=args.timeout)
                receipt["timed_out"] = False
            except subprocess.TimeoutExpired:
                receipt["timed_out"] = True
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            finally:
                # Do not leave a server child holding the GPU after its parent exits.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        receipt["returncode"] = child.returncode
        receipt["elapsed_seconds"] = time.monotonic() - start
    receipt["engine_sha256_after"] = sha(ENGINE)
    assert receipt["engine_sha256_after"] == EXPECTED
    if args.isolated_copy:
        receipt["isolated_executable_sha256_after"] = sha(executable)
        assert receipt["isolated_executable_sha256_after"] == EXPECTED
        machine_cache = executable.parent / "cache/machine.json"
        if machine_cache.exists():
            shutil.copy2(machine_cache, out / "generated-machine-cache.json")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in ["returncode", "timed_out", "elapsed_seconds", "actual_inference"]}))


if __name__ == "__main__":
    main()
