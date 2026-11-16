#!/usr/bin/env python3
"""Time a real engine start of an image model: exec -> /health answers, then SIGTERM -> exit.

    reloadbench.py --served krea2 \
        [--model-override /dev/shm/x.rad] [--reps 3] [--out results/reload.jsonl] [--log-dir DIR]

The command is the one radiance manager runs for [model:NAME] of radiance.conf (build/bin/radiance
--config radiance.conf --served-model-name NAME), plus --profile-ops so the engine prints its
load-profile events. The model file is dropped from the page cache before every start.
"""
import argparse
import glob
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--served", required=True, help="the [model:NAME] section of radiance.conf")
    ap.add_argument("--config", default=os.path.join(ROOT, "radiance.conf"))
    ap.add_argument("--model-override")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--port", type=int, default=18977)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--label", default="disk")
    ap.add_argument("--binary", help="engine binary instead of build/bin/radiance")
    ap.add_argument("--home", help="RADIANCE_HOME instead of build/radiance_home")
    ap.add_argument("--extra", default="", help="more engine arguments, as --extra='--flag value'")
    ap.add_argument("--gen", action="store_true",
                    help="after ready, generate one fixed-seed picture and record its sha256")
    ap.add_argument("--evict-glob", default="", help="also drop these files from the page cache")
    ap.add_argument("--no-profile", action="store_true", help="omit --profile-ops")
    a = ap.parse_args()

    cmd = [a.binary or os.path.join(ROOT, "build/bin/radiance"), "--config", a.config,
           "--served-model-name", a.served, "--host", "127.0.0.1", "--port", str(a.port)]
    if a.model_override:
        cmd += ["--model", a.model_override]   # the command line wins over the section
    resolved = subprocess.run(cmd + ["--print-config"], capture_output=True, text=True, check=True).stdout
    model = next(l.split()[1] for l in resolved.splitlines() if l.startswith("--model "))
    cmd += a.extra.split()
    if not a.no_profile:
        cmd.append("--profile-ops")
    env = dict(os.environ, RADIANCE_HOME=a.home or os.path.join(ROOT, "build/radiance_home"))
    os.makedirs(a.log_dir, exist_ok=True)

    for rep in range(a.reps):
        for path in [model] + (glob.glob(a.evict_glob) if a.evict_glob else []):
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        log_path = os.path.join(a.log_dir, f"{a.served}-{a.label}-{rep}.log")
        with open(log_path, "w") as log:
            t0 = time.monotonic()
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            ready = None
            while time.monotonic() - t0 < 300:
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=1) as r:
                        if r.status == 200:
                            ready = time.monotonic() - t0
                            break
                except Exception:
                    time.sleep(0.01)
            picture = gen_s = None
            if ready is not None and a.gen:
                # An edit of a fixed reference picture: the edit-only models take nothing else.
                ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref.png")
                tg = time.monotonic()
                r = subprocess.run(
                    ["curl", "-s", "-m", "600", f"http://127.0.0.1:{a.port}/v1/images/edits",
                     "-F", "prompt=turn the gradient into a sunset over the sea", "-F", "seed=1234",
                     "-F", "response_format=b64_json", "-F", f"image=@{ref}"],
                    capture_output=True, text=True)
                try:
                    picture = hashlib.sha256(
                        json.loads(r.stdout)["data"][0]["b64_json"].encode()).hexdigest()
                except Exception:
                    picture = "error: " + r.stdout[:300]
                gen_s = time.monotonic() - tg
            t1 = time.monotonic()
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            stop = time.monotonic() - t1
        row = {"id": a.served, "label": a.label, "model": model, "rep": rep, "profiled": not a.no_profile,
               "gib": os.path.getsize(model) / 2**30, "ready_s": ready, "stop_s": stop,
               "exit": p.returncode, "picture": picture, "gen_s": gen_s, "log": log_path}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        if ready is None:
            print(f"start failed, see {log_path}", file=sys.stderr)
            return 1
        time.sleep(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
