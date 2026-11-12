"""Prose decode benchmark: tokens/round and tokens/s from the server's own timings.
usage: prosebench.py MODEL [greedy|sampled] [extra json]"""
import json, os, sys, time, urllib.request
BASE = os.environ.get("BASE", "http://192.168.2.191:8000")
SAVE = os.environ.get("SAVE", "")
PROMPTS = {
 "essay":   "Write a detailed, well-structured essay of about 500 words on how tides work and why there are two high tides a day.",
 "story":   "Write a short story of about 500 words about a lighthouse keeper who finds a message in a bottle. Vivid, literary prose.",
 "explain": "Explain to a curious teenager, in about 500 words of flowing paragraphs (no lists), why the Roman Empire declined.",
 "email":   "Write a warm but professional email of about 350 words to a client explaining that their kitchen renovation will be delayed three weeks, why, and what we will do about it.",
 "review":  "Write a thoughtful 450-word review of an imaginary restaurant called The Copper Kettle, covering food, service, atmosphere and value.",
 "advice":  "My friend wants to quit a stable job to start a bakery. In about 450 words of conversational prose, lay out how they should think about the decision.",
}
CODE = {
 "lru":   "Write a complete, well-commented Python implementation of an LRU cache with O(1) get and put, plus a small test harness. Code only.",
 "dag":   "Write a Python module that topologically sorts a DAG given as an adjacency dict, detects cycles with a clear error, and includes unit tests using unittest. Code only.",
 "parse": "Write a TypeScript function that parses a cron expression (5 fields, with ranges, steps and lists) into arrays of allowed values, with input validation. Code only.",
 "go":    "Write a Go program implementing a concurrent worker pool that fetches a list of URLs with a per-request timeout and prints a summary. Code only.",
}
REASON = {
 "sched": "Five meetings A-E must be placed in slots 1-5. A is before B. C is not adjacent to A. D is in slot 3 or 4. E is immediately after B. List every valid schedule and explain your reasoning, then answer as JSON {\"schedules\": [[...]]}.",
 "critic": "You are a strict reviewer. Review this product description for clarity, accuracy risks, tone and persuasiveness, and return JSON with fields clarity, accuracy, tone, persuasiveness (each {score 0-100, comment}) and overall_comment: \"The AeroPress Go is a compact coffee maker that brews smooth, rich coffee in about a minute. It packs into its own mug, weighs under a pound, and cleans up in seconds, so it is ideal for travel, camping or the office. Uses paper micro-filters; brews one to three cups per press.\"",
 "math":  "A tank fills through pipe A in 6 hours and pipe B in 9 hours, and drains through pipe C in 12 hours. All three are opened at once for 2 hours, then C is closed. How long in total until the tank is full? Show the reasoning and give the final answer.",
}
def main():
    global PROMPTS
    which = os.environ.get("SET", "prose")
    effort = "none"
    if which == "code": PROMPTS = CODE
    if which == "reason": PROMPTS = REASON; effort = "medium"
    if which == "long":
        ctx = open("/opt/radiance/docs/GUIDE.md").read()[:90000]
        PROMPTS = {"guide-"+k: "Here is a technical guide.\n\n" + ctx + "\n\n" + q for k, q in {
            "summary": "In about 450 words of flowing prose, summarize what this guide says about building and testing.",
            "explain": "In about 450 words of flowing prose, explain to a new contributor how kernels and plugins fit together according to this guide."}.items()}

    model = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "greedy"
    extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    tot = dict(out=0, ms=0.0, dn=0, da=0); lps = []
    def one(item):
        name, p = item
        body = {"model": model, "max_tokens": 800 if which == "prose" else 3000, "reasoning_effort": effort, "seed": 42,
                "messages": [{"role": "user", "content": p}]}
        if mode == "greedy": body["temperature"] = 0
        body.update(extra)
        r = urllib.request.urlopen(urllib.request.Request(BASE + "/v1/chat/completions",
            json.dumps(body).encode(), {"Authorization": "Bearer local", "Content-Type": "application/json"}), timeout=1800)
        d = json.load(r); u = d["usage"]; t = d.get("timings", {})
        if SAVE: open(f"{SAVE}_{name}.txt","w").write(d["choices"][0]["message"]["content"] or "")
        lp = (d["choices"][0].get("logprobs") or {}).get("content") or []
        out, ms, dn, da = u["completion_tokens"], t.get("predicted_ms", 0), t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        print(f"  {name:8s} out {out:4d}  {1000*out/max(ms,1):6.1f} tok/s  acc {da}/{dn}", flush=True)
        return out, ms, dn, da, [x["logprob"] for x in lp]
    from concurrent.futures import ThreadPoolExecutor
    par = int(os.environ.get("PAR", "1")); t0 = time.time()
    with ThreadPoolExecutor(par) as ex: res = list(ex.map(one, PROMPTS.items()))
    wall = time.time() - t0
    for out, ms, dn, da, l in res:
        for k, v in zip(tot, (out, ms, dn, da)): tot[k] += v
        lps += l
    if par > 1: print(f"parallel {par}: {tot['out']} tokens in {wall:.1f}s wall = {tot['out']/wall:.1f} tok/s aggregate")
    rounds = tot["dn"] / 15
    if lps: print(f"mean logprob of emitted tokens {sum(lps)/len(lps):.3f} over {len(lps)}; share below -3: {sum(l < -3 for l in lps)/len(lps):.3f}")
    print(f"{model} {mode} {extra or ''}: {1000*tot['out']/tot['ms']:.1f} tok/s, {tot['out']/rounds:.2f} tok/round, {tot['ms']/rounds:.1f} ms/round")
main()
