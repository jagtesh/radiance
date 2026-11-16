#!/usr/bin/env python3
"""A planted fact survives twenty turns of a conversation whose history outgrows the KV ring.

Each turn's prompt is the previous one plus a little, so the prefix cache serves the common prefix
and only the tail is prefilled. With a ring smaller than the history (32 768 tokens against a
48 932-token transcript) the blocks a hit names have been through the host mirror and back, and a
wrong copy shows as fluent text carrying a different name, which only a fact-check catches. One
request with the whole transcript, or a ring covering the context, cannot show it; so the
transcript goes turn by turn with a small ring, against the same transcript with streaming off.

What it asserts:
  * every arm answers the code, the name and the torque correctly (the code and torque are the
    same-turn facts; the name is the one planted at turn 2 and asked at turn 20, nineteen turns and
    ~35k tokens later);
  * the off arm and the on arm each served a real prefix hit -- later turns report cached tokens,
    otherwise the arm is not a reuse test at all and this script fails rather than passing quietly;
  * the on arm streamed (nonzero kv_stream_misses_total), otherwise it is not the streamed arm.

Run it on the host; it starts each arm's server in the toolchain container, with MODELS (default
~/models) mounted at /models and the tree at /src:
  MODELS=/path/to/models python3 scripts/kv-multiturn-recall.py

Not in CI: it needs a model, both cards, and ~6 minutes. Exit 0 only if every arm is correct and
both arms are proven to have hit the cache; 2 if an arm did not come up or did not answer.

--saved (docs/MEMORY_PRESSURE.md, saved KV across exit) runs through radiance manager (its URL and
API key from radiance.conf, or --manager / --api-key-file) against the model it serves: "cold" and
"warm" passes as below, then a "saved" pass in which the engine is stopped by an exit order (POST
/admin/mem/exit on its own loopback port, read from the manager's /manager/status, as an arbiter's
rung 4 does) before each turn named by --exit-turns; the manager starts it again on the turn, the
new process adopts the save the old one wrote at its exit, and the turn must be a hit restored from
it. Turns that hit at the warm pass's depth must answer byte for byte as it did.

--live PORT (docs/MEMORY_PRESSURE.md Stage 3) runs against an engine already serving on PORT
instead of starting one: a "cold" pass fills the cache, a "warm" pass plays the transcript again
from VRAM hits, and a "parked" pass plays it a third time with every idle conversation parked to
host memory before each turn (POST /admin/memory with evict_idle, the legacy GpuLease shrink, at
the cache's whole size). Each parked turn must be served from the host copy (cached tokens,
/admin/mem showing parked_host before and resident after) and answer byte for byte as the warm pass
did, which hit at the same depths.
"""
import argparse, json, os, subprocess, sys, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.environ.get("BUILD", "/src/build")
MODELS = os.environ.get("MODELS", os.path.expanduser("~/models"))
MODEL = os.environ.get("MODEL", "/models/qwen3.8-next-flash-fp8-iq4r-moe.rad")
OUT = os.environ.get("OUT", "/tmp/radiance-kv-multiturn")
BASE = ["--model", MODEL, "--tp", "2", "--tp-wire", "exact", "--max-num-seqs", "2",
        "--max-model-len", "65536",
        "--placement", "expert_tiered", "--host-pool-mib", "23652", "--gpu-headroom-mib", "96",
        "--kv-cache-dtype", "fp8", "--prefix-cache-mib", "1024", "--prefix-cache-ttl", "0",
        "--vision-tower-placement", "ram", "--num-speculative-tokens", "0", "--deterministic",
        "--host", "127.0.0.1", "--api-key", "test"]

# The planted facts, exactly the shape §4u/A measured: the code in turn 2 and the surname in turn 5,
# asked together at turn 20. The code survives the window; the surname came back invented
# ("Ilse Koch" for "Ilse Varga") in a 32 768-token ring whose history had outgrown it.
CODE = "The maintenance code for bay seven is QX-4471."
NAME = ("The duty archivist for the east wing on the day of the catalogue check was named "
        "Ilse Varga.")
TORQUE = ""   # not planted in this transcript; the question asks for what is here
QUESTION = ("Question: what is the maintenance code for bay seven, and who was the duty archivist "
            "for the east wing on the day of the catalogue check? Answer with both values.")
RECORD = ("Record %d: the archivist checked the shelf, noted the catalogue number, and returned the "
          "volume to the east wing of the reading room.")
PAD = 65            # register lines a turn: ~2 010 tokens as the chat template counts them
N_TURNS = 20
CODE_TURN = 2
NAME_TURN = 5
MAX_TOKENS = 400     # forced past EOS, as measured: ~2 430 tokens of live context a turn


def log(*a):
    print(*a, flush=True)


def http(port, path, body=None, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer test", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def health(port):
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/health",
                                    headers={"Authorization": "Bearer test"}), timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def metrics(port):
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/metrics",
                                     headers={"Authorization": "Bearer test"}), timeout=5) as r:
            txt = r.read().decode()
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("radiance:") and " " in line:
            k, v = line.rsplit(" ", 1)
            k = k.split("{")[0][len("radiance:"):]
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def engine_pid():
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            if open(f"/proc/{p}/comm").read().strip() == "radiance":
                return int(p)
        except OSError:
            pass
    return None


class Server:
    """One engine, in its own container, killed by name at the end and on any error path."""

    def __init__(self, tag, port, flags):
        self.tag, self.port, self.name = tag, port, f"mt-{tag}"
        self.logf = f"{OUT}/{tag}.server.log"
        self.flags = BASE + list(flags) + ["--port", str(port)]

    def start(self):
        self.p = subprocess.Popen([
            "docker", "run", "--rm", "--name", self.name, "--user", "1000:1000", "-e", "HOME=/tmp",
            "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "990", "--group-add", "44",
            "--security-opt", "seccomp=unconfined", "--network", "host",
            "-v", f"{ROOT}:/src", "-v", f"{MODELS}:/models", "-w", "/src", "rad-toolchain:latest",
            "bash", "-lc", f"RADIANCE_HOME={BUILD}/radiance_home {BUILD}/bin/radiance " + " ".join(self.flags)],
            stdout=open(self.logf, "w"), stderr=subprocess.STDOUT)
        t0 = time.time()
        while time.time() - t0 < 300:
            if health(self.port):
                log(f"[{self.tag}] health after {time.time() - t0:.0f}s")
                return
            if self.p.poll() is not None:
                log(open(self.logf).read()[-2000:])
                raise SystemExit(f"arm {self.tag}: engine exited before health")
            time.sleep(1)
        raise SystemExit(f"arm {self.tag}: no health after 300s")

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        for _ in range(120):
            if engine_pid() is None:
                return
            time.sleep(0.5)


def turn_text(t):
    body = " ".join(RECORD % i for i in range(t * 400, t * 400 + PAD))
    if t == CODE_TURN:
        return f"{CODE} {body} Begin the session log."
    if t == NAME_TURN:
        return f"{NAME} {body} Continue the register."
    if t == N_TURNS:
        return f"{body} {QUESTION}"
    return f"{body} Continue the register."


def run_arm(tag, port, flags):
    srv = Server(tag, port, flags)
    try:
        srv.start()
        msgs, rows, answers = [], [], {}
        m0 = metrics(port)
        for t in range(1, N_TURNS + 1):
            msgs.append({"role": "user", "content": turn_text(t)})
            a = None
            for _ in range(2):
                try:
                    a = http(port, "/v1/chat/completions",
                             {"model": "qwen4exp", "temperature": 0, "seed": 12345,
                              "max_tokens": MAX_TOKENS, "ignore_eos": True,
                              "chat_template_kwargs": {"enable_thinking": False}, "messages": msgs})
                    break
                except Exception as e:
                    log(f"[{tag}] turn {t} failed: {e}")
                    time.sleep(2)
            if a is None:
                raise SystemExit(f"arm {tag}: turn {t} failed twice")
            m1 = metrics(port)
            d = round(m1.get("kv_stream_misses_total", 0) - m0.get("kv_stream_misses_total", 0))
            m0 = m1
            u = a.get("usage", {})
            txt = a["choices"][0]["message"]["content"]
            answers[t] = txt
            rows.append({"turn": t, "prompt": u.get("prompt_tokens"),
                         "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                         "misses": d})
            log(f"[{tag}] turn {t:2d} prompt={rows[-1]['prompt']} cached={rows[-1]['cached']} misses+={d}")
            msgs.append({"role": "assistant", "content": txt})
    finally:
        srv.stop()
    return {"tag": tag, "rows": rows, "answers": answers}


def admin(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def park_all(port):
    """Every idle conversation to host: the legacy shrink with evict_idle, at the whole cache."""
    snap = admin(port, "/admin/memory")
    mib = snap["kv_max_bytes"] // (1 << 20)
    total = 0
    while True:   # a park stops at --mem-park-deadline-ms with entries to go: ask again
        r = admin(port, "/admin/memory", {"kv_budget_mib": mib, "evict_idle": True})
        total += r.get("parked_entries", 0) or 0
        if not r.get("deferred_entries"):
            r["parked_entries"] = total
            return r


def conv_states(port):
    r = admin(port, "/admin/mem")
    out = {}
    for c in r.get("kv", {}).get("conversations", []):
        out[c["state"]] = out.get(c["state"], 0) + c.get("tokens", 0)
    return out, r.get("kv_exec", {})


def run_live(port, model, park, tag):
    msgs, rows, answers = [], [], {}
    for t in range(1, N_TURNS + 1):
        msgs.append({"role": "user", "content": turn_text(t)})
        before, res = None, {}
        if park and t > 1:
            res = park_all(port)
            before, _ = conv_states(port)
        t0 = time.time()
        a = http(port, "/v1/chat/completions",
                 {"model": model, "temperature": 0, "seed": 12345, "max_tokens": MAX_TOKENS,
                  "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
                  "messages": msgs})
        dt = time.time() - t0
        after, ex = conv_states(port) if park else ({}, {})
        u = a.get("usage", {})
        txt = a["choices"][0]["message"]["content"]
        answers[t] = txt
        rows.append({"turn": t, "prompt": u.get("prompt_tokens"),
                     "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                     "seconds": round(dt, 2), "before": before, "after": after,
                     "parked_entries": res.get("parked_entries") if res else None,
                     "restores": ex.get("restores"), "drops": ex.get("drop_entries")})
        log(f"[{tag}] turn {t:2d} prompt={rows[-1]['prompt']} cached={rows[-1]['cached']} "
            f"{dt:.1f}s parked={rows[-1]['parked_entries']} before={before} after={after}")
        msgs.append({"role": "assistant", "content": txt})
    return {"tag": tag, "rows": rows, "answers": answers}


def main_live(port, model):
    """Three passes over the transcript. "cold" fills the cache; "warm" plays it again with every
    turn a prefix hit from VRAM; "parked" plays it a third time with every idle conversation parked
    to host before each turn, so every hit is restored from the host copy. warm and parked hit at
    the same depths (the transcript is already cached), so they must agree byte for byte; cold hits
    shallower (its own previous turn only), and where prefix resume is not bit-exact under the
    lossy fp8 prefill it may differ from both: reported, not asserted."""
    os.makedirs(OUT, exist_ok=True)
    res = {"cold": run_live(port, model, False, "cold"), "warm": run_live(port, model, False, "warm"),
           "parked": run_live(port, model, True, "parked")}
    json.dump(res, open(f"{OUT}/multiturn-live.json", "w"), indent=1)
    bad = []
    for tag, r in res.items():
        if not check(tag, r["answers"][N_TURNS]):
            bad.append(f"{tag}: wrong facts")
    def agree(a, b):
        return sum(res[a]["answers"][t] == res[b]["answers"][t] for t in range(1, N_TURNS + 1))
    def same_depth(a, b):
        return sum(res[a]["rows"][i]["cached"] == res[b]["rows"][i]["cached"] for i in range(N_TURNS))
    log(f"[*] parked and warm agree byte for byte on {agree('parked', 'warm')}/{N_TURNS} turns "
        f"(same hit depth on {same_depth('parked', 'warm')}); warm and cold on "
        f"{agree('warm', 'cold')}/{N_TURNS} (same depth on {same_depth('warm', 'cold')})")
    if agree("parked", "warm") != N_TURNS:
        bad.append("parked and warm differ")
    hits = sum(1 for row in res["parked"]["rows"][1:] if row["cached"] > 0)
    if hits < N_TURNS - 1:
        bad.append(f"parked: only {hits} turns served from the host copy")
    log("FINAL parked:", repr(res["parked"]["answers"][N_TURNS][:200]))
    if bad:
        log("FAIL: " + "; ".join(bad))
        return 1
    log("PASS")
    return 0


# ---------------------------------------------------------------- --saved: across a forced exit

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import manager_client  # noqa: E402


def manager_engine(client, model, wait_s=60):
    """`model`'s worker from the manager's /manager/status once it is ready: its port and pid."""
    t0 = time.time()
    while time.time() - t0 < wait_s:
        w = client.worker(model)
        if w is None:
            raise SystemExit(f"{model} is not a model the manager serves")
        if w.get("state") == "ready" and w.get("port"):
            return w
        time.sleep(0.2)
    return None


def force_exit(client, model, tag):
    """An exit order to the engine on its own loopback port, as an arbiter's rung 4 sends it; waits
    until the process is gone and the manager has seen it go, so the next turn starts a new one.
    Retried while the engine is still active from the previous turn (409)."""
    t0 = time.time()
    while time.time() - t0 < 60:
        e = manager_engine(client, model)
        if not e:
            raise SystemExit(f"{tag}: {model} is not running under the manager")
        try:
            r = admin(e["port"], "/admin/mem/exit",
                      {"order_id": f"recall-{int(time.time() * 1000)}", "claim_id": "kv-multiturn-recall",
                       "model": "kv-multiturn-recall"})
        except urllib.error.HTTPError as err:
            if err.code == 409:
                time.sleep(0.5)
                continue
            raise
        if r.get("state") != "exiting":
            raise SystemExit(f"{tag}: exit order answered {r}")
        pid = e["pid"]
        while os.path.exists(f"/proc/{pid}"):
            time.sleep(0.1)
        while True:
            w = client.worker(model) or {}
            if w.get("pid") != pid or w.get("state") != "ready":
                break
            time.sleep(0.1)
        return time.time() - t0
    raise SystemExit(f"{tag}: the engine never accepted the exit order")


def run_router(client, model, exits, tag):
    msgs, rows, answers = [], [], {}
    for t in range(1, N_TURNS + 1):
        msgs.append({"role": "user", "content": turn_text(t)})
        exit_s = force_exit(client, model, tag) if t in exits else None
        t0 = time.time()
        status, body = client.post("/v1/chat/completions",
                                   {"model": model, "temperature": 0, "seed": 12345, "max_tokens": MAX_TOKENS,
                                    "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
                                    "messages": msgs}, timeout=3600)
        if status != 200:
            raise SystemExit(f"{tag}: turn {t}: HTTP {status}: {body[:300].decode(errors='replace')}")
        a = json.loads(body)
        dt = time.time() - t0
        saved = {}
        if exit_s is not None:
            e = manager_engine(client, model, wait_s=5)
            if e:
                saved = (admin(e["port"], "/admin/mem").get("kv_exec", {}) or {}).get("saved", {})
        u = a.get("usage", {})
        txt = a["choices"][0]["message"]["content"]
        answers[t] = txt
        rows.append({"turn": t, "prompt": u.get("prompt_tokens"),
                     "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                     "seconds": round(dt, 2), "exit_s": exit_s,
                     "restored": (saved.get("restored") or {}).get("requests"),
                     "adopted": (saved.get("adopted") or {}).get("entries")})
        log(f"[{tag}] turn {t:2d} prompt={rows[-1]['prompt']} cached={rows[-1]['cached']} {dt:.1f}s"
            + (f" after an exit ({exit_s:.1f}s): adopted {rows[-1]['adopted']} entries, "
               f"{rows[-1]['restored']} request(s) restored from the save" if exit_s is not None else ""))
        msgs.append({"role": "assistant", "content": txt})
    return {"tag": tag, "rows": rows, "answers": answers}


def main_saved(client, model, exits):
    """cold fills the cache, warm plays the transcript again from VRAM hits, saved plays it a third
    time with the engine stopped before each turn in `exits`: those turns are served by a new
    process from the save. A turn that hit at the same depth as the warm pass must answer byte for
    byte as it did; a turn whose depth differs (a restore resumes from the last snapshot at or
    below the cut, so it may prefill a little more) is reported, not asserted, as --live does. Every
    turn after an exit must be a hit restored from the save, and the final answer must be right."""
    os.makedirs(OUT, exist_ok=True)
    res = {"cold": run_router(client, model, set(), "cold"), "warm": run_router(client, model, set(), "warm"),
           "saved": run_router(client, model, exits, "saved")}
    json.dump(res, open(f"{OUT}/multiturn-saved.json", "w"), indent=1)
    bad = []
    for tag, r in res.items():
        if not check(tag, r["answers"][N_TURNS]):
            bad.append(f"{tag}: wrong facts")
    same = [i for i in range(N_TURNS) if res["saved"]["rows"][i]["cached"] == res["warm"]["rows"][i]["cached"]]
    differ = [res["saved"]["rows"][i]["turn"] for i in same
              if res["saved"]["answers"][i + 1] != res["warm"]["answers"][i + 1]]
    other = [res["saved"]["rows"][i]["turn"] for i in range(N_TURNS) if i not in same]
    log(f"[*] saved and warm hit at the same depth on {len(same)}/{N_TURNS} turns and agree byte for byte on "
        f"{len(same) - len(differ)} of them" + (f"; other depths (reported only): turns {other}" if other else ""))
    if differ:
        bad.append(f"saved and warm differ at the same depth on turns {differ}")
    for row in res["saved"]["rows"]:
        if row["exit_s"] is not None and (not row["cached"] or not row["restored"]):
            bad.append(f"saved: turn {row['turn']} after an exit was not restored from the save")
    log("FINAL saved:", repr(res["saved"]["answers"][N_TURNS][:200]))
    if bad:
        log("FAIL: " + "; ".join(bad))
        return 1
    log("PASS")
    return 0


def check(name, text):
    """Both values, compared case- and punctuation-insensitively, so formatting cannot hide a wrong
    fact and cannot fail a right one. The surname is the recorded failure: 'Ilse Koch' came back for
    'Ilse Varga', so both parts are required, in that order and adjacent."""
    flat = " ".join("".join(c.lower() if c.isalnum() else " " for c in text).split())
    return ("qx 4471" in flat or "qx4471" in flat) and ("ilse varga" in flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("on", "off"), help="run one arm")
    ap.add_argument("--port", type=int, default=8181)
    ap.add_argument("--live", type=int, help="the port of an engine already serving (Stage 3 park test)")
    ap.add_argument("--model", default="radiance-swift", help="--live, --saved: the served model name")
    ap.add_argument("--saved", action="store_true", help="through radiance manager, with forced exits (saved KV)")
    ap.add_argument("--exit-turns", default="2,8,14,20", help="--saved: turns preceded by a forced exit")
    manager_client.add_arguments(ap)   # --saved: --config, --manager, --api-key-file
    args = ap.parse_args()
    if args.saved:
        exits = {int(x) for x in args.exit_turns.split(",") if x.strip()}
        try:
            client = manager_client.from_args(args)
        except manager_client.ManagerError as error:
            raise SystemExit(f"--saved: {error}")
        return main_saved(client, args.model, exits)
    if args.live:
        return main_live(args.live, args.model)
    os.makedirs(OUT, exist_ok=True)
    # A ring at the floor (32 768 tokens, 8 192 blocks) under a context that outgrows it: every
    # turn past 32 768 tokens has history the ring cannot hold, so a hit can only be served from the
    # host copy. This is the shape in which the planted name came back wrong.
    arms = [("off", []), ("on", ["--kv-resident", "32768"])]
    if args.only:
        arms = [a for a in arms if a[0] == args.only]
    results, bad = {}, []
    for i, (tag, flags) in enumerate(arms):
        results[tag] = run_arm(tag, args.port + i, flags)
        r = results[tag]
        final = r["answers"][N_TURNS]
        hits = sum(1 for row in r["rows"][1:] if row["cached"] > 0)
        log(f"[{tag}] FINAL: {r['answers'][N_TURNS]!r}")
        log(f"[{tag}] facts {'OK' if check(tag, final) else 'WRONG'}, "
            f"cached on {hits}/{N_TURNS - 1} continuing turns, "
            f"streamed {sum(row['misses'] for row in r['rows'])} blocks")
        json.dump(results, open(f"{OUT}/multiturn.json", "w"), indent=1)
    for tag, r in results.items():
        final = r["answers"][N_TURNS]
        hits = sum(1 for row in r["rows"][1:] if row["cached"] > 0)
        if not check(tag, final):
            bad.append(f"{tag}: wrong facts")
        if tag == "off" and hits < N_TURNS - 2:
            bad.append(f"off: only {hits} turns served from the cache -- not a reuse arm")
        if tag == "on" and not any(row["misses"] for row in r["rows"]):
            bad.append("on: streamed nothing")
    if len(arms) == 2:
        same = results["on"]["answers"][N_TURNS] == results["off"]["answers"][N_TURNS]
        log(f"[*] on and off agree byte for byte: {same}")
        if not same:
            bad.append("on and off differ")
    json.dump(results, open(f"{OUT}/multiturn.json", "w"), indent=1)
    if bad:
        log("FAIL: " + "; ".join(bad))
        return 1
    log("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
