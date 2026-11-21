"""Capture Inkling chain queries for replay_tree.py with the canonical local engine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import struct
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


def verify_live_tree(dump, steps, answer, nodes, log, replay_prefixes=None):
    """Walk the submitted tree along the returned tokens, checking every target input."""
    inputs = {int(step): list(map(int, ids.split())) for step, ids in
              re.findall(r"step (\d+) in: \[([0-9 ]+)\]", log)}
    tokens = answer["tokens"]
    offset = matched = alternatives = 0
    for step in steps:
        if offset + 1 >= len(tokens):
            break
        def read(name):
            return struct.unpack(f"<{nodes}i", (dump / f"{step}-query-dspark.{name}.bin").read_bytes())
        draft, parents = read("tokens"), read("parents")
        if inputs.get(step + 1) != [tokens[offset], *draft]:
            raise ValueError(f"Target input differs from the submitted tree at step {step}")
        if any(not 0 <= parent <= index for index, parent in enumerate(parents)):
            raise ValueError(f"Invalid parent at step {step}")
        parent = 0
        offset += 1
        took_alternative = False
        while offset < len(tokens):
            children = [i for i, p in enumerate(parents) if p == parent]
            child = next((i for i in children if draft[i] == tokens[offset]), None)
            if child is None:
                break
            alternatives += child != children[0]
            took_alternative |= child != children[0]
            matched += 1
            offset += 1
            parent = child + 1
        if replay_prefixes is not None and took_alternative and offset + 1 < len(tokens):
            replay_prefixes.append((step + 1, offset))
    # A final verification may accept beyond the requested generation limit.
    if offset < len(tokens) - 1 or not 0 <= answer["timings"]["draft_n_accepted"] - matched <= nodes:
        raise ValueError("Emitted tokens and verification counts disagree")
    return dict(matched=matched, alternate_children_accepted=alternatives)


def replay_prefix(url, dump, head, ids, tokens, step, offset):
    """Compare the next proposal to a fresh prefill ending at the same anchor."""
    import numpy as np
    from replay_tree import from_bf16, round_bf16

    before = set(dump.glob("*-query-dspark.tokens.bin"))
    response = request(url, "completion", dict(prompt=ids + tokens[:offset], n_predict=4,
                       temperature=0, cache_prompt=False, return_tokens=True, draft_ngram_tokens=0))
    if response["timings"]["cache_n"]:
        raise ValueError("Expected a fresh replay")
    clean = min(int(f.name.split("-")[0]) for f in set(dump.glob("*-query-dspark.tokens.bin")) - before)

    def proposal(s, anchor):
        def read(name, dtype):
            return np.fromfile(dump / f"{s}-query-{name}.bin", dtype=dtype)
        hidden = from_bf16(read("output_hidden", "<u2"))
        ring = from_bf16(read("dspark.conditioning", "<u2")).reshape(-1, len(hidden))
        base = round_bf16(read("dspark.base_logits", "<f4"))
        _, scores = head.score(hidden, ring[(len(ids) + offset - 1) % len(ring)], base, anchor,
                               np.zeros(256, dtype=np.float32))
        paths = [()]
        for p, token in zip(read("dspark.parents", "<i4"), read("dspark.tokens", "<i4")):
            paths.append(paths[p] + (int(token),))
        return scores, set(paths[1:])

    live_scores, live_paths = proposal(step, tokens[offset])
    clean_anchor = response["tokens"][0]
    clean_scores, clean_paths = proposal(clean, clean_anchor)
    return dict(step=step, offset=offset, same_anchor=clean_anchor == tokens[offset],
                same_top_token=bool(live_scores.argmax() == clean_scores.argmax()),
                shared_paths=len(live_paths & clean_paths),
                relative_l2=float(np.linalg.norm(live_scores - clean_scores) / np.linalg.norm(clean_scores)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for the captures and trace log")
    parser.add_argument("--suite", choices=["short", "long", "widths"], required=True)
    parser.add_argument("--port", type=int, default=18795)
    parser.add_argument("--tree-nodes", type=int, choices=range(7, 16),
                        help="Verify the live DSpark tree and record accepted alternate children")
    parser.add_argument("--check-replay", action="store_true",
                        help="Compare five off-branch next proposals per prompt to cold prefill")
    args = parser.parse_args()
    if args.check_replay and (not args.tree_nodes or args.suite == "widths"):
        parser.error("--check-replay requires --tree-nodes and a short or long capture")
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
    if args.tree_nodes:
        options.update({"draft-tree": "on", "num-speculative-tokens": args.tree_nodes})
    config = out / "probe.conf"
    config.write_text(f"[model:{name}]\n" + "".join(f"{k} = {v}\n" for k, v in options.items()))
    env = dict(os.environ, RADIANCE_HOME=str(ROOT / "build/radiance_home"),
               RADIANCE_DUMP_BUF="dspark.tokens,dspark.base_logits:7,output_hidden:7,dspark.conditioning:16",
               RADIANCE_DUMP_BYTES="6000000", RADIANCE_DUMP_DIR=str(dump))
    if args.tree_nodes:
        env["RADIANCE_DUMP_BUF"] = "dspark.tokens,dspark.parents"
    if args.check_replay:
        from replay_tree import Head
        head = Head(options["model"])
        env["RADIANCE_DUMP_BUF"] += ",dspark.base_logits:1,output_hidden:1,dspark.conditioning:16"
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
                if args.tree_nodes:
                    prefixes = []
                    record["tree"] = verify_live_tree(dump, steps, answer, args.tree_nodes,
                                                      Path(log.name).read_text(), prefixes)
                    if args.check_replay:
                        record["clean_replay"] = [replay_prefix(url, dump, head, ids, answer["tokens"], s, n)
                                                  for s, n in prefixes[:5]]
                (out / f"{key}.json").write_text(json.dumps(record))
                for p in dump.glob("*.bin"):
                    if "-query-" not in p.name:
                        p.unlink()
        finally:
            worker.terminate()
            worker.wait(timeout=60)


if __name__ == "__main__":
    main()
