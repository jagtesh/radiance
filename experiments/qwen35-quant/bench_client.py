"""bench_client.py -- one speed method for both engines, through their OpenAI-compatible servers.

  prefill  /v1/completions with a wikitext-2 prompt of 512 or 2048 tokens and max_tokens 1, a
           different stretch of text every repetition (no prefix-cache hit possible); tok/s is the
           server's prompt token count over the request's wall time, median of REPS.
  decode   /v1/completions streamed, a 64-token prompt, 128 tokens with ignore_eos at temperature 0,
           at 1, 4 and 8 concurrent streams; per-stream tok/s is (tokens - 1) over first-to-last
           token time, aggregate is all streams' tokens after their first over the wall time from
           the first first-token to the last last-token. Median of REPS rounds, one warm-up round.

Usage: bench_client.py URL MODEL TOKENIZER_JSON WIKI_TEST_RAW OUT.json
"""
import json, statistics, sys, threading, time, urllib.request
from tokenizers import Tokenizer

URL, MODEL, TOK, WIKI, OUT = sys.argv[1:6]
REPS = 5
tok = Tokenizer.from_file(TOK)
ids = tok.encode(open(WIKI, encoding="utf-8").read(), add_special_tokens=False).ids
# Prompts start past the KL corpus's 64 chunks (64 x 512 tokens), each its own stretch.
cursor = [64 * 512]


def take(n):
    s = tok.decode(ids[cursor[0]:cursor[0] + n])
    cursor[0] += n
    return s


def post(body, stream=False):
    req = urllib.request.Request(URL + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer local"})
    return urllib.request.urlopen(req, timeout=600)


def prefill(n):
    out = []
    for r in range(REPS + 1):
        body = {"model": MODEL, "prompt": take(n), "max_tokens": 1, "temperature": 0,
                "cache_prompt": False}
        t0 = time.monotonic()
        res = json.loads(post(body).read())
        dt = time.monotonic() - t0
        if r == 0:
            continue                                  # warm-up
        out.append({"prompt_tokens": res["usage"]["prompt_tokens"], "s": dt,
                    "tok_s": res["usage"]["prompt_tokens"] / dt})
    return {"n": n, "median_tok_s": statistics.median(o["tok_s"] for o in out), "runs": out}


def stream_one(prompt, res, barrier):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 128, "temperature": 0,
            "ignore_eos": True, "stream": True, "cache_prompt": False}
    barrier.wait()
    times = []
    with post(body, stream=True) as f:
        for raw in f:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            ch = d.get("choices") or []
            if ch and ch[0].get("text"):
                times.append(time.monotonic())
    res.append(times)


def decode(conc):
    rounds = []
    for r in range(REPS + 1):
        res, barrier = [], threading.Barrier(conc)
        th = [threading.Thread(target=stream_one, args=(take(64), res, barrier)) for _ in range(conc)]
        for t in th: t.start()
        for t in th: t.join()
        if r == 0:
            continue
        per = [(len(t) - 1) / (t[-1] - t[0]) for t in res if len(t) > 1]
        first, last = min(t[0] for t in res), max(t[-1] for t in res)
        rounds.append({"per_stream_tok_s": statistics.median(per),
                       "aggregate_tok_s": sum(len(t) - 1 for t in res) / (last - first),
                       "chunks": [len(t) for t in res]})
    return {"streams": conc,
            "median_per_stream_tok_s": statistics.median(x["per_stream_tok_s"] for x in rounds),
            "median_aggregate_tok_s": statistics.median(x["aggregate_tok_s"] for x in rounds),
            "rounds": rounds}


report = {"url": URL, "model": MODEL, "prefill": [prefill(512), prefill(2048)],
          "decode": [decode(1), decode(4), decode(8)]}
json.dump(report, open(OUT, "w"), indent=1)
for p in report["prefill"]:
    print(f"prefill {p['n']:5d}: {p['median_tok_s']:9.1f} tok/s")
for d in report["decode"]:
    print(f"decode  x{d['streams']}: {d['median_per_stream_tok_s']:7.1f} tok/s a stream, "
          f"{d['median_aggregate_tok_s']:7.1f} aggregate  (chunks {d['rounds'][0]['chunks']})")
