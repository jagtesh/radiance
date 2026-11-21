"""Capture Inkling chain queries for replay_tree.py with the canonical local engine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SHORT = {
    "cache-code": (
        "# Implement a bounded LRU cache with an injectable monotonic clock for TTL expiration.\n"
        "from collections import OrderedDict\nimport time\n\nclass TTLCache:\n"
        "    def __init__(self, capacity, ttl, clock=time.monotonic):\n        self.capacity = capacity\n"
    ),
    "probability": (
        "A bag contains six red, five blue, and four green counters. Draw five without replacement. "
        "Calculate, using exact fractions, the probability that each color occurs at least once. "
        "Show the reasoning.\nSolution: The total number of unordered samples is"
    ),
    "toposort-code": (
        "# Topological sort using Kahn's algorithm. Include isolated vertices, handle duplicate edges, "
        "and raise ValueError for a cycle.\nfrom collections import deque\n\n"
        "def topological_sort(vertices, edges):\n    vertices = list(vertices)\n"
    ),
    "modular": (
        "Let a_n = 3^n + 4^n. Find every positive integer n less than 100 for which a_n is divisible "
        "by 13. Show the residue cycle and verify your result.\nSolution: Modulo 13, the powers of 3 are"
    ),
}


def request(url, path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=400) as response:
        return json.load(response)


def measure_widths(url, out):
    ledger = "".join(f"Audit row {i:03d}: reading {(i * 271) % 997:03d} units.\n" for i in range(350))
    start = ledger[:ledger.index("Audit row 003")]
    prompt = "Transcribe the following ledger exactly, in order.\n<ledger>\n" + ledger + "</ledger>\nExact transcription:\n" + start
    body = dict(prompt=prompt, n_predict=512, temperature=0, seed=42, cache_prompt=True, return_tokens=True)
    request(url, "completion", dict(body, n_predict=8, draft_ngram_tokens=7))

    def counters():
        with urllib.request.urlopen(url + "metrics", timeout=10) as response:
            raw = response.read().decode()
        return {key: float(value) for key, value in re.findall(
            r"^radiance:(\w+)\{[^}]*\} ([\d.e+-]+)$", raw, re.M)
            if key.startswith(("ngram_first", "engine_step", "decode_tokens", "draft_tokens"))}

    result = []
    reference = None
    for cap in (7, 15, 11, 11, 15, 7, 15, 7, 11):
        before = counters()
        answer = request(url, "completion", dict(body, draft_ngram_tokens=cap))
        after = counters()
        counts = {k: v - before[k] for k, v in after.items()}
        tokens = answer["tokens"]
        if (len(tokens) != 512 or not ledger[len(start):].startswith(answer["content"])
                or (reference is not None and reference != tokens)
                or counts["ngram_first_gpu_rows_total"] != 0
                or counts["ngram_first_drafted_total"] != counts["ngram_first_accepted_total"]):
            raise ValueError("Width control did not reproduce the ledger with prompt lookup")
        reference = tokens
        result.append(dict(cap=cap, cache_n=answer["timings"]["cache_n"], counters=counts,
                           output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest()))
    (out / "widths.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the captures and trace log")
    parser.add_argument("--suite", choices=["short", "long", "widths"], required=True)
    parser.add_argument("--port", type=int, default=18795)
    args = parser.parse_args()
    with socket.socket() as available:
        available.bind(("127.0.0.1", args.port))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dump = out / "dump"
    dump.mkdir()
    long = args.suite != "short"
    prompts = SHORT
    if args.suite == "long":
        path = ROOT / "results/ngram-first/decode-profiles/confirm-df16/measurements/prompts.json"
        prompts = {p["id"]: p["prompt"].split("user\n", 1)[1].split("<|im_end|>", 1)[0]
                   for p in json.loads(path.read_text()) if p["id"] in ("code-cache", "reason-schedule")}
    name = "inkling-tree-study"
    options = {
        "model": ROOT / "models/inkling-2-mini/inkling-2-mini-m2xfp4.rad",
        "kernels": "libr4d", "kv-cache-dtype": "bf16", "num-speculative-tokens": 7,
        "draft-ngram-first": "on", "draft-ngram-max": 15, "max-num-seqs": 1,
        "mm-max-patches": 0, "placement": "expert_tiered", "vram-reserve-mib": 4096,
        "max-model-len": 16384 if long else 1024, "max-num-batched-tokens": 256 if long else 64,
        "host-pool-mib": 8192 if long else 6144, "host": "127.0.0.1", "port": args.port,
        "log-level": "info" if args.suite == "widths" else "trace", "layout-cache": "off",
    }
    if long:
        options["override-chat-template"] = ROOT / "deploy/chat-templates/inkling-2-mini.jinja"
    config = out / "probe.conf"
    config.write_text(f"[model:{name}]\n" + "".join(f"{k} = {v}\n" for k, v in options.items()))
    env = dict(os.environ, RADIANCE_HOME=str(ROOT / "build/radiance_home"),
               RADIANCE_DUMP_BUF="dspark.tokens,dspark.base_logits:7,output_hidden:7,dspark.conditioning:16",
               RADIANCE_DUMP_BYTES="6000000", RADIANCE_DUMP_DIR=str(dump))
    url = f"http://127.0.0.1:{args.port}/"
    with (out / "worker.log").open("w") as log:
        worker = subprocess.Popen([ROOT / "build/bin/radiance", "--config", config,
                                   "--served-model-name", name], env=env, stdout=log, stderr=log)
        try:
            for _ in range(120):
                if worker.poll() is not None:
                    raise RuntimeError(f"Worker exited during startup. See {log.name}")
                try:
                    if request(url, "health"):
                        break
                except urllib.error.URLError:
                    time.sleep(1)
            else:
                raise TimeoutError("Worker did not become ready")
            if args.suite == "widths":
                measure_widths(url, out)
                return
            for key, prompt in prompts.items():
                before = set(dump.glob("*-query-dspark.tokens.bin"))
                text = prompt
                if long:
                    text = request(url, "apply-template", dict(model=name, reasoning_effort="none",
                                   messages=[dict(role="user", content=prompt)]))["prompt"]
                ids = request(url, "tokenize", dict(content=text, add_special=not long))["tokens"]
                answer = request(url, "completion", dict(prompt=ids, n_predict=512 if long else 256,
                                 temperature=0, seed=42, cache_prompt=False, return_tokens=True,
                                 draft_ngram_tokens=0))
                steps = sorted(int(p.name.split("-")[0])
                               for p in set(dump.glob("*-query-dspark.tokens.bin")) - before)
                if answer["timings"]["cache_n"] or not steps:
                    raise RuntimeError(f"Expected a cold query trace for {key}")
                record = dict(prompt=prompt, prompt_ids=ids, tokens=answer["tokens"],
                              text=answer["content"], steps=steps, timings=answer["timings"])
                (out / f"{key}.json").write_text(json.dumps(record))
                for p in dump.glob("*.bin"):
                    if "-query-" not in p.name:
                        p.unlink()
        finally:
            worker.terminate()
            worker.wait(timeout=60)


if __name__ == "__main__":
    main()
