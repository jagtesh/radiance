#!/usr/bin/env python3
"""Stage 0 of the memory pressure manager (docs/MEMORY_PRESSURE.md §13): real per-model memory
footprints, Swift decode throughput, and the calibration file.

  mem-footprint.py engine --model krea2 --renders 512x512:2:none,512x512:2:default --out f.json
      Start build/bin/radiance with the model's radiance.conf section (the manager's command line) on a
      spare port, sample sysfs mem_info_vram_used and the process's DRM fdinfo every 50 ms, record
      the load peak, the idle footprint and each workload's peak, then stop it.
  mem-footprint.py decode --port 18510 --runs 5
      Greedy chat requests against a running text engine; decode tok/s per run.
  mem-footprint.py calib --stage0 runtime/mem/stage0 --out runtime/mem/calib.json
      Fold rad-membench's JSON lines and the footprint files into calib.json.

A footprint run needs the card to itself (Swift unloaded through the router); see
docs/MEMORY_PRESSURE_STAGE0.md for the procedure that was followed.
"""
import argparse
import base64
import io
import json
import uuid
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from drm_memory import descendants, resident_client_memory  # noqa: E402

DEVICE = "0000:03:00.0"
SYSFS = Path(f"/sys/bus/pci/devices/{DEVICE}")
GIB = 1 << 30
PROMPT = ("Write a detailed, step-by-step explanation of how a hash table handles collisions with open "
          "addressing and with chaining, including the trade-offs of each.")


def sysfs(name):
    return int((SYSFS / name).read_text())


class Sampler:
    """sysfs used and the process tree's private resident VRAM, every `interval` seconds."""

    def __init__(self, pid=None, interval=0.05):
        self.pid, self.interval, self.samples = pid, interval, []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            t = time.monotonic()
            try:
                own = resident_client_memory(DEVICE, pids=descendants(self.pid)) if self.pid else 0
                self.samples.append((t, sysfs("mem_info_vram_used"), own))
            except OSError:
                pass
            self.stop.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def window(self, t0, t1=None):
        rows = [s for s in self.samples if s[0] >= t0 and (t1 is None or s[0] <= t1)]
        if not rows:
            return {}
        gaps = [1000 * (b[0] - a[0]) for a, b in zip(rows, rows[1:])]
        return {"sysfs_used_peak": max(r[1] for r in rows), "sysfs_used_last": rows[-1][1],
                "process_peak": max(r[2] for r in rows), "process_last": rows[-1][2],
                "samples": len(rows), "max_gap_ms": round(max(gaps), 1) if gaps else 0}


def model_command(name, port):
    """The engine command line the manager runs for [model:NAME] of radiance.conf, on `port`."""
    argv = [str(ROOT / "build/bin/radiance"), "--config", str(ROOT / "radiance.conf"),
            "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port)]
    return argv, {"RADIANCE_HOME": str(ROOT / "build/radiance_home")}


def multipart(fields, image):
    boundary = "footprint-" + uuid.uuid4().hex
    parts = []
    for key, value in fields.items():
        value = json.dumps(value) if isinstance(value, bool) else str(value)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="input.png"\r\n'
              f'Content-Type: application/octet-stream\r\n\r\n'.encode(), image.read_bytes(), f'\r\n--{boundary}--\r\n'.encode()]
    return b"".join(parts), "multipart/form-data; boundary=" + boundary


def drop_flag(argv, flag, has_value=True):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = has_value
            continue
        out.append(a)
    return out


def post(url, body, headers=None, timeout=1800):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers or {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def decode_once(base, model, max_tokens, prompt=PROMPT):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "top_k": 1, "seed": 7, "stream": False, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.monotonic()
    r = post(base + "/v1/chat/completions", body)
    wall = time.monotonic() - t0
    t = r.get("timings") or {}
    n = (r.get("usage") or {}).get("completion_tokens", 0)
    return {"tokens": n, "wall_s": round(wall, 3), "decode_tok_s": t.get("predicted_per_second"),
            "prompt_ms": t.get("prompt_ms"), "text_head": r["choices"][0]["message"].get("content", "")[:60]}


def decode_runs(base, model, runs, max_tokens):
    rows = [decode_once(base, model, max_tokens) for _ in range(runs + 1)][1:]   # first run warms
    tps = [r["decode_tok_s"] for r in rows if r["decode_tok_s"]]
    return {"runs": rows, "mean_tok_s": statistics.mean(tps) if tps else None,
            "stdev_tok_s": statistics.stdev(tps) if len(tps) > 1 else 0.0,
            "min_tok_s": min(tps) if tps else None, "max_tok_s": max(tps) if tps else None,
            "identical_outputs": len({(r["tokens"], r["text_head"]) for r in rows}) == 1}


def render(base, model, size, steps, lora, editing, out_dir):
    from PIL import Image, ImageDraw
    width, height = map(int, size.split("x"))
    body = {"model": model, "prompt": "A blue ceramic cup on a wooden table beside a green plant, soft window light.",
            "steps": steps, "seed": 519, "size": size}
    if lora == "none":
        body["loras"] = []
    elif lora not in ("default", "omit"):
        body["lora_profile"] = lora
    if editing:
        image = Image.new("RGB", (width, height), "#d0c8ac")
        ImageDraw.Draw(image).rectangle((width // 3, height // 3, 2 * width // 3, 2 * height // 3), fill="#2859ad")
        ref = out_dir / f"reference-{size}.png"
        image.save(ref)
        fields = dict(body)
        if "loras" in fields:
            fields["loras"] = json.dumps(fields["loras"])
        payload, ctype = multipart(fields, ref)
        r = post(base + "/v1/images/edits", payload, {"Content-Type": ctype})
    else:
        r = post(base + "/v1/images/generations", body)
    data = base64.b64decode(r["data"][0]["b64_json"])
    return list(Image.open(io.BytesIO(data)).size)


def cmd_engine(args):
    port = args.port
    argv, env = model_command(args.model, port)
    for flag in args.drop:
        argv = drop_flag(argv, flag)
    full_env = {**os.environ, **env}
    for kv in args.env:
        k, v = kv.split("=", 1)
        full_env[k] = v
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".log")
    report = {"model": args.model, "argv": argv, "env_extra": args.env, "sysfs_used_before": sysfs("mem_info_vram_used"),
              "vram_total": sysfs("mem_info_vram_total"), "workloads": []}
    base = f"http://127.0.0.1:{port}"
    with log_path.open("wb") as log:
        t_start = time.monotonic()
        proc = subprocess.Popen(argv, env=full_env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            with Sampler(proc.pid) as s:
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"engine exited with {proc.returncode}; see {log_path}")
                    try:
                        urllib.request.urlopen(base + "/health", timeout=2)
                        break
                    except OSError:
                        pass
                    if time.monotonic() - t_start > 600:
                        raise RuntimeError("engine not ready after 600 s")
                    time.sleep(0.2)
                t_ready = time.monotonic()
                report["load_seconds"] = round(t_ready - t_start, 2)
                time.sleep(2.0)
                report["load"] = s.window(t_start)
                report["idle"] = s.window(time.monotonic() - 1.0)
                for spec in filter(None, args.renders.split(",")):
                    size, steps, lora = spec.split(":")
                    t0 = time.monotonic()
                    row = {"size": size, "steps": int(steps), "lora": lora}
                    try:
                        row["output"] = render(base, args.model, size, int(steps), lora, args.edit, args.out.parent)
                        row["ok"] = True
                    except Exception as exc:   # record and stop: a failed render can leave the engine odd
                        row.update(ok=False, error=str(exc)[:300])
                    time.sleep(0.5)
                    row["seconds"] = round(time.monotonic() - t0, 2)
                    row.update(s.window(t0))
                    row["idle_after"] = s.window(time.monotonic() - 0.4)
                    report["workloads"].append(row)
                    print(args.model, json.dumps(row), flush=True)
                    if not row["ok"]:
                        break
                if args.decode_runs:
                    t0 = time.monotonic()
                    d = decode_runs(base, args.served or args.model, args.decode_runs, args.max_tokens)
                    d.update(s.window(t0))
                    report["decode"] = d
                    print(args.model, json.dumps({k: v for k, v in d.items() if k != "runs"}), flush=True)
                report["final_idle"] = s.window(time.monotonic() - 1.0)
        except Exception as exc:
            report["error"] = str(exc)
            print(args.model, "error:", exc, flush=True)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    # The engine's own receipt: pool sizes and the budget table.
    text = log_path.read_text(errors="replace")
    report["log_receipt"] = [l for l in text.splitlines()
                             if l.startswith(("vram_", "host_pool", "I load:", "W ", "I mover:", "I kv: the pool"))
                             or "RADIANCE_EXPERIMENT" in l][:40]
    report["sysfs_used_after"] = sysfs("mem_info_vram_used")
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if "error" not in report else 1


def cmd_decode(args):
    r = decode_runs(f"http://127.0.0.1:{args.port}", args.model, args.runs, args.max_tokens)
    print(json.dumps(r, indent=2))
    return 0


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                rows.append(json.loads(line))
    return rows


def engine_budget(log):
    """The engine's own VRAM budget table (the startup report), in bytes."""
    import re
    units = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
    out = {}
    if not log.exists():
        return out
    for line in log.read_text(errors="replace").splitlines():
        m = re.match(r"\s*(already held|activation arena|step staging|hardware queues|static weights|kv cache)\s+([\d.]+) (B|KiB|MiB|GiB)", line)
        if m and m.group(1) not in out:
            out[m.group(1).replace(" ", "_")] = int(float(m.group(2)) * units[m.group(3)])
        m = re.search(r"kv_cond .*= +([\d.]+) (MiB|GiB)", line)
        if m and "kv_cond" not in out:
            out["kv_cond"] = int(float(m.group(1)) * units[m.group(2)])
    return out


def cmd_calib(args):
    d = args.stage0
    rows = []
    for p in sorted(d.glob("*.jsonl")):
        for r in read_jsonl(p):
            r["source"] = p.name
            rows.append(r)

    def pick(pred, key, agg=max):
        vals = [r[key] for r in rows if pred(r) and r.get(key) is not None and r.get(key) >= 0]
        return agg(vals) if vals else None

    idle = lambda r: r["source"] != "under-decode.jsonl"   # noqa: E731
    big = lambda r: r.get("bytes", 0) >= GIB   # noqa: E731
    h2d = pick(lambda r: idle(r) and r["test"] == "bw" and r["dir"] == "h2d" and big(r) and r["par"] == 1, "gib_s", statistics.median)
    d2h = pick(lambda r: idle(r) and r["test"] == "bw" and r["dir"] == "d2h" and big(r) and r["par"] == 1, "gib_s", statistics.median)
    file_direct = pick(lambda r: r["test"] == "file" and r.get("direct") == 1 and r.get("copy") == 1 and r.get("threads", 0) >= 4
                       and r.get("bytes", 0) >= 3 * GIB and "layout" in r.get("path", ""), "gib_s", statistics.median)
    file_container = pick(lambda r: r["test"] == "file" and r.get("direct") == 1 and r.get("copy") == 1 and ".rad" in r.get("path", ""),
                          "gib_s", statistics.median)
    disk_write = pick(lambda r: r["test"] == "write" and "mem-spill" in r.get("dir", "") and r.get("direct") == 1, "gib_s", statistics.median)
    commit = [r for r in rows if r["test"] == "commit" and r.get("gap_ms") and r["bytes"] >= GIB]
    commit = commit or [r for r in rows if r["test"] == "commit" and r.get("gap_ms")]
    xp = [r for r in rows if r["test"] == "xproc" and r["mode"] == "commit" and r.get("child_commit_fit_before") == 0 and r["commit_ok_ms"] >= 0]
    xc = [r for r in rows if r["test"] == "xproc" and r["mode"] == "credit" and r["child_sysfs_credit_ms"] >= 0]
    one = [r for r in commit if r["pieces"] == 1]
    calib = {
        "schema": 1,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(SYSFS),
        "note": "Stage 0 of docs/MEMORY_PRESSURE.md; see docs/MEMORY_PRESSURE_STAGE0.md. Kept under "
                "runtime/mem/ (not the board's /dev/shm mem-state-dir) so it survives reboots.",
        "h2d_bps": int(h2d * GIB) if h2d else None,
        "d2h_bps": int(d2h * GIB) if d2h else None,
        "file_to_vram_bps": int(file_direct * GIB) if file_direct else None,
        "container_to_vram_bps": int(file_container * GIB) if file_container else None,
        "disk_write_bps": int(disk_write * GIB) if disk_write else None,
        "commit_us_per_gib": round(statistics.median(r["commit_us_per_gib"] for r in one), 1) if one else None,
        "decommit_us_per_gib": round(statistics.median(r["decommit_us_per_gib"] for r in one), 1) if one else None,
        "map_call_us": None,
        "free_credit_ms": round(max(r["child_sysfs_credit_ms"] for r in xc), 2) if xc else None,
        "xproc_commit_ms": round(max(r["commit_ok_ms"] for r in xp), 2) if xp else None,
        "restore_fixed_us": {},
        "footprints": {},
        "raw_dir": str(d),
    }
    many = [r for r in commit if r["pieces"] >= 64]
    if many:
        r = many[0]
        calib["map_call_us"] = round(r["commit_us_per_gib"] * r["bytes"] / GIB / r["pieces"], 1)
    pins = {r["bytes"]: r for r in rows if r["test"] == "pin"}
    calib["pin_ms"] = {str(b): {"hostmalloc": r["hostmalloc_ms"], "hostfree": r["hostfree_ms"],
                                "register": r["register_ms"], "unregister": r["unregister_ms"]} for b, r in pins.items()}
    calib["restore_fixed_us"] = {"HostStore": 50, "LayoutCache": 2000, "Container": 2000, "SpillFile": 2000,
                                 "Rebuild": 10_000_000}
    for p in sorted(d.glob("footprint-*.json")):
        f = json.loads(p.read_text())
        # fdinfo's private bytes (resident - shared) leave out VMem-backed pools, which amdgpu
        # reports as shared; the sysfs delta is the whole footprint, but only when the card was
        # settled (empty) before the engine started.
        before = f.get("sysfs_used_before", 0)
        settled = before < (512 << 20)
        delta = (lambda w: (w.get("sysfs_used_peak", 0) - before) if settled and w else None)
        entry = {"load_seconds": f.get("load_seconds"), "card_settled_before": settled,
                 "idle_sysfs_delta_bytes": delta(f.get("idle")),
                 "idle_private_fdinfo_bytes": (f.get("idle") or {}).get("process_last"),
                 "engine_budget": engine_budget(p.with_suffix(".log"))}
        for w in f.get("workloads", []):
            if w.get("ok"):
                entry[f"peak_{w['size']}_{w['lora']}"] = {"sysfs_delta": delta(w), "private_fdinfo": w.get("process_peak")}
        if f.get("decode"):
            entry["decode_mean_tok_s"] = f["decode"].get("mean_tok_s")
            entry["decode_peak_sysfs_delta_bytes"] = delta(f["decode"])
        calib["footprints"][p.stem.replace("footprint-", "")] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(calib, indent=2) + "\n")
    print(json.dumps(calib, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--model", required=True, help="model name in runtime/llama-swap/active.yaml")
    e.add_argument("--served", help="served name for chat requests (default: --model)")
    e.add_argument("--port", type=int, default=19140)
    e.add_argument("--renders", default="", help="size:steps:lora,...  lora = none ([] sent) | omit (field left out) | default | <profile>")
    e.add_argument("--edit", action="store_true", help="renders go to /v1/images/edits with a reference image")
    e.add_argument("--decode-runs", type=int, default=0)
    e.add_argument("--max-tokens", type=int, default=256)
    e.add_argument("--drop", action="append", default=[], help="drop a flag and its value from the profile command")
    e.add_argument("--env", action="append", default=[], help="K=V added to the engine's environment")
    e.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("decode")
    d.add_argument("--port", type=int, required=True)
    d.add_argument("--model", default="radiance-swift")
    d.add_argument("--runs", type=int, default=5)
    d.add_argument("--max-tokens", type=int, default=256)
    c = sub.add_parser("calib")
    c.add_argument("--stage0", type=Path, default=ROOT / "runtime/mem/stage0")
    c.add_argument("--out", type=Path, default=ROOT / "runtime/mem/calib.json")
    args = ap.parse_args()
    return {"engine": cmd_engine, "decode": cmd_decode, "calib": cmd_calib}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
