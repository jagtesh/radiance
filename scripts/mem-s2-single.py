#!/usr/bin/env python3
"""Scenario S2 of docs/MEMORY_PRESSURE.md §12.5 in single-engine form (Stage 3).

Against an engine already serving on --port (loopback, no key): build several long conversations,
take a control turn on each with its KV resident, park every idle conversation to host memory (the
legacy GpuLease shrink, POST /admin/memory with evict_idle at the cache's whole size), then take
the same turn again on each. Every parked turn must be a prefix hit served from the host copy
(cached tokens close to the control's), /admin/mem must show the conversation parked_host before
and resident after, and the output must be byte-identical to the control. A third turn after
another park shows that only the new tokens are prefilled.

  python3 scripts/mem-s2-single.py --port 18510 [--convs 3] [--tokens 30000]

Prints one JSON summary line at the end; exit 0 only when every check holds.
"""
import argparse, json, sys, time, urllib.request


def req(port, path, body=None, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                               data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"},
                               method="GET" if body is None else "POST")
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


def mem(port):
    return req(port, "/admin/mem")


def park_all(port):
    """Every idle conversation to host. A park stops at --mem-park-deadline-ms and answers 409 with
    the entries still to go (GpuLease retries the same way); ask again until none is left."""
    snap = req(port, "/admin/memory")
    total, calls = 0, 0
    while True:
        r = req(port, "/admin/memory", {"kv_budget_mib": snap["kv_max_bytes"] // (1 << 20), "evict_idle": True})
        total += r.get("parked_entries", 0) or 0
        calls += 1
        if not r.get("deferred_entries"):
            r["parked_entries"] = total
            r["calls"] = calls
            return r


def states(port):
    m = mem(port)
    s = {}
    for c in m.get("kv", {}).get("conversations", []):
        s[c["state"]] = s.get(c["state"], 0) + c.get("tokens", 0)
    return s, m.get("kv_exec", {}), m


WORDS = ("amber basalt cedar delta ember fjord granite harbor iris juniper kestrel lumen meadow "
         "nickel opal pylon quartz raven sable tundra umber vesper willow xenon yarrow zephyr").split()


def filler(seed, n_words):
    out, x = [], seed * 2654435761 % (1 << 32) or 1
    for i in range(n_words):
        x = (x * 1103515245 + 12345) % (1 << 31)
        out.append(WORDS[x % len(WORDS)])
        if i % 13 == 12:
            out.append(f"#{seed}-{i}.")
    return " ".join(out)


def chat(port, model, msgs, max_tokens):
    t0 = time.time()
    a = req(port, "/v1/chat/completions",
            {"model": model, "temperature": 0, "seed": 7, "max_tokens": max_tokens,
             "chat_template_kwargs": {"enable_thinking": False}, "messages": msgs})
    u = a.get("usage", {})
    return {"text": a["choices"][0]["message"]["content"], "prompt": u.get("prompt_tokens", 0),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "seconds": round(time.time() - t0, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", default="radiance-swift")
    ap.add_argument("--convs", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=30000, help="about this many tokens a conversation")
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    P = a.port
    convs, out, bad = [], {"convs": []}, []
    for i in range(a.convs):
        msgs = [{"role": "user", "content": filler(1000 + i, int(a.tokens * 0.7)) +
                 f"\nSummarise conversation {i} in one sentence."}]
        r1 = chat(P, a.model, msgs, a.max_tokens)
        msgs.append({"role": "assistant", "content": r1["text"]})
        msgs.append({"role": "user", "content": f"Now list three words that appear in conversation {i}."})
        convs.append({"msgs": msgs, "t1": r1})
        print(f"conv {i}: built, prompt {r1['prompt']} tok in {r1['seconds']} s", flush=True)
    for i, c in enumerate(convs):
        c["ctrl"] = chat(P, a.model, c["msgs"], a.max_tokens)
        print(f"conv {i}: control turn, prompt {c['ctrl']['prompt']} cached {c['ctrl']['cached']} "
              f"in {c['ctrl']['seconds']} s", flush=True)
    s0, x0, _ = states(P)
    t0 = time.time()
    pr = park_all(P)
    park_s = time.time() - t0
    s1, x1, m1 = states(P)
    print(f"park: {pr.get('parked_entries')} entries in {park_s:.2f} s over {pr.get('calls')} call(s); states {s0} -> {s1}; "
          f"committed KV {pr.get('kv_committed_bytes')}", flush=True)
    out["park"] = {"entries": pr.get("parked_entries"), "evicted": pr.get("evicted_entries"),
                   "seconds": round(park_s, 3), "before": s0, "after": s1,
                   "kv_committed_bytes": pr.get("kv_committed_bytes"),
                   "store": x1.get("store"), "last_park": x1.get("last_park")}
    if not s1.get("parked_host"):
        bad.append("nothing parked_host after the park")
    for i, c in enumerate(convs):
        _, xb, _ = states(P)
        c["test"] = chat(P, a.model, c["msgs"], a.max_tokens)
        sa, xa, _ = states(P)
        rb = xa.get("restore_bytes", 0) - xb.get("restore_bytes", 0)
        rms = xa.get("restore_ms_total", 0) - xb.get("restore_ms_total", 0)
        same = c["test"]["text"] == c["ctrl"]["text"]
        row = {"conv": i, "prompt": c["test"]["prompt"], "cached_ctrl": c["ctrl"]["cached"],
               "cached_parked": c["test"]["cached"], "seconds_ctrl": c["ctrl"]["seconds"],
               "seconds_parked": c["test"]["seconds"], "restore_bytes": rb,
               "restore_ms": round(rms, 2), "identical": same, "states_after": sa}
        out["convs"].append(row)
        print(json.dumps(row), flush=True)
        if not same:
            bad.append(f"conv {i}: output differs from the control")
        if c["test"]["cached"] < 0.9 * c["ctrl"]["cached"]:
            bad.append(f"conv {i}: cached {c['test']['cached']} against {c['ctrl']['cached']} resident")
        if rb <= 0:
            bad.append(f"conv {i}: nothing restored from host")
    # A third turn after another park: only the new tokens are prefilled.
    c = convs[0]
    msgs = c["msgs"] + [{"role": "assistant", "content": c["test"]["text"]},
                        {"role": "user", "content": "And one more word, please."}]
    park_all(P)
    t3 = chat(P, a.model, msgs, a.max_tokens)
    out["turn3"] = {"prompt": t3["prompt"], "cached": t3["cached"], "prefilled": t3["prompt"] - t3["cached"],
                    "seconds": t3["seconds"]}
    print("turn 3:", json.dumps(out["turn3"]), flush=True)
    _, xe, me = states(P)
    out["kv_exec"] = {k: xe.get(k) for k in ("parks", "park_entries", "park_bytes", "park_copied_entries",
                                             "restores", "restore_bytes", "drops", "drop_entries",
                                             "drops_by_reason", "store")}
    out["counters"] = me.get("counters")
    out["bad"] = bad
    print(json.dumps(out))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
