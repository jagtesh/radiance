#!/usr/bin/env python3
"""A short use-case benchmark for any OpenAI-compatible chat endpoint: outcome and speed.

One file, standard library only, no project behind it: point it at a base URL and a model.
It runs a fixed mix of tasks and scores what came back, so two builds, two quantisations or two
models can be compared on whether the answer was right as well as on how fast it arrived.

  qa       short questions with one right answer                  answer found in the reply
  code     small Python functions                                 the function passes its tests
  tools    function calling, one case where no call is wanted     the right call and arguments
  agent    a three-turn tool conversation (query, act, report)    each turn's call or answer
  copy     edit-and-return of code, JSON and prose (mostly copy)  exact after normalising
  prefill  a long document and a lookup in it, then a second      the value; prompt tokens/s,
           question over the same document                        cold and warm first token
  prose    open writing                                           not scored: length, repetition

Every task runs at each temperature (default 0 and 1) with fixed seeds. No output limit is sent:
a reply runs to its own end, because a cut answer cannot be judged. One still running after
--task-timeout seconds is abandoned and left unscored, reported as cut (so is one that stopped
at a limit the server imposed).

  usecase_bench.py --base-url http://127.0.0.1:8000/v1 --model NAME --api-key-file FILE
  OPENAI_API_KEY=... usecase_bench.py --base-url https://host/v1 --model NAME --concurrency 4

--concurrency N sends N tasks at once and reports aggregate tokens a second.
--out FILE writes every reply as JSON; --compare FILE prints this run beside an earlier one.
--metrics-url is optional, for a server that exports Prometheus counters of its decode steps
and draft proposals (--metric-names); nothing else depends on it.
The code tasks run what the model wrote, in a subprocess with a timeout; --no-exec skips them.
"""
import argparse, concurrent.futures, json, os, random, re, subprocess, sys, tempfile, time, urllib.request


# ------------------------------------------------------------------ the tasks
def contains(pattern):
    return lambda r: bool(re.search(pattern, r["content"], re.I))


def code_block(text):
    blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else text


def norm_lines(text):
    lines = [l.rstrip() for l in text.strip().splitlines()]
    return "\n".join(l for l in lines if l)


def runs(tests):
    def check(r):
        if ARGS.no_exec:
            return None
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.py")
            with open(path, "w") as f:
                f.write(code_block(r["content"]) + "\n\n" + tests + "\nprint('PASS')\n")
            try:
                p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True,
                                   timeout=10, cwd=d)
            except subprocess.TimeoutExpired:
                return False
            return p.returncode == 0 and "PASS" in p.stdout
    return check


def calls(name, **want):
    def check(r):
        for c in r["tool_calls"]:
            if c.get("name") != name:
                continue
            try:
                a = json.loads(c.get("arguments") or "{}")
            except ValueError:
                return False
            return all(re.search(p, str(a.get(k, "")), re.I) for k, p in want.items())
        return False
    return check


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_flights", "description": "Find flights between two airports on a date.",
        "parameters": {"type": "object", "properties": {
            "origin": {"type": "string", "description": "IATA code"},
            "destination": {"type": "string", "description": "IATA code"},
            "date": {"type": "string", "description": "YYYY-MM-DD"}},
            "required": ["origin", "destination", "date"]}}},
    {"type": "function", "function": {
        "name": "send_email", "description": "Send an email.",
        "parameters": {"type": "object", "properties": {
            "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
            "required": ["to", "subject", "body"]}}},
    {"type": "function", "function": {
        "name": "run_sql", "description": "Run a read-only SQL query on the orders database "
                                          "(table orders: id, customer, total, created_at).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
]


def module_source(fn):
    """A repetitive module: the copy task returns all of it with one name changed."""
    out = ["import json", "import os", "", "", f"def {fn}(path):",
           "    with open(path) as f:", "        return json.load(f)", ""]
    for name in ("users", "orders", "invoices", "products", "sessions", "payments"):
        out += ["", f"def export_{name}(path, out_dir):",
                f"    config = {fn}(path)",
                f"    rows = config.get('{name}', [])",
                f"    target = os.path.join(out_dir, '{name}.json')",
                "    with open(target, 'w') as f:",
                "        json.dump(rows, f, indent=2)",
                f"    print('wrote', len(rows), '{name}', 'using', {fn}.__name__)",
                "    return target", ""]
    return "\n".join(out).rstrip() + "\n"


def records(status_from=None, status_to=None):
    rng = random.Random(7)
    rows = []
    for i in range(24):
        s = rng.choice(["pending", "active", "closed"])
        if s == status_from:
            s = status_to
        rows.append({"id": 1000 + i, "owner": rng.choice(["ana", "bo", "chen", "dee", "eli"]),
                     "status": s, "amount": rng.randint(10, 999)})
    return rows


PARAGRAPH = (
    "The harbour at Vessel Point was built in three stages, and each stage left its mark on the "
    "town. The first quay, laid in rough granite, was meant only for the fishing fleet, which in "
    "those years numbered eleven boats and employed most of the families on the hill. The second "
    "stage added a breakwater after the winter storm that sank four of those boats at their "
    "moorings; the insurers refused to pay until it was finished, and the town borrowed against "
    "the next two seasons of catch to pay the masons. The third stage, the long pier, came with "
    "the railway, and with it came the summer visitors, the two hotels, and the argument about "
    "the fish market that has not been settled to this day. Older residents still give "
    "directions by the stages: the bakery is at the second, the school is above the first, and "
    "nobody, they will tell you, has any business past the third after dark.")


def ledger(lines, key):
    rng = random.Random(11)
    rows, answer = [], None
    for i in range(lines):
        v = rng.randint(10000, 99999)
        if i == key:
            answer = v
        rows.append(f"Record {i}: the access code for station {i} is {v}, last audited in "
                    f"{rng.randint(2001, 2024)} by team {rng.choice('ABCDEFGH')}.")
    return "\n".join(rows), answer


def settings(lines, key):
    rng = random.Random(13)
    rows, answer = [], None
    for i in range(lines):
        v = rng.choice(["on", "off", "auto"]) + "-" + str(rng.randint(100, 999))
        if i == key:
            answer = v
        rows.append(f"service.node{i}.mode = {v}    # region {rng.choice(['eu', 'us', 'ap'])}, "
                    f"tier {rng.randint(1, 4)}")
    return "\n".join(rows), answer


def tasks(prefill_lines):
    t = []

    def add(cat, name, prompt, check, tools=None):
        t.append(dict(cat=cat, name=name, messages=[{"role": "user", "content": prompt}],
                      check=check, tools=tools))

    for name, q, pat in [
        ("capital", "What is the capital of Australia? Answer in one word.", r"\bCanberra\b"),
        ("multiply", "What is 17 times 23? Reply with the number only.", r"\b391\b"),
        ("symbol", "What is the chemical symbol for gold?", r"\bAu\b"),
        ("year", "In which year did the Second World War end?", r"\b1945\b"),
        ("planet", "Which planet in our solar system is the largest?", r"\bJupiter\b"),
        ("author", "Who wrote the novel Pride and Prejudice?", r"\bAusten\b"),
        ("unit", "How many metres are in 3.5 kilometres? Reply with the number only.", r"\b3[,.]?500\b"),
        ("logic", "Tom is taller than Sam. Sam is taller than Raj. Who is the shortest? "
                  "Answer with the name only.", r"\bRaj\b"),
    ]:
        add("qa", name, q, contains(pat))

    add("code", "palindrome",
        "Write a Python function is_palindrome(s) that returns True if s reads the same forwards "
        "and backwards, ignoring case and every character that is not a letter or digit. "
        "Reply with one Python code block.",
        runs("assert is_palindrome('A man, a plan, a canal: Panama')\n"
             "assert not is_palindrome('hello')\nassert is_palindrome('')\n"
             "assert is_palindrome('No lemon, no melon')"))
    add("code", "intervals",
        "Write a Python function merge_intervals(intervals) that takes a list of [start, end] "
        "lists and returns the merged, sorted list of non-overlapping intervals; intervals that "
        "touch are merged. Reply with one Python code block.",
        runs("assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
             "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
             "assert merge_intervals([]) == []\n"
             "assert merge_intervals([[5,7],[1,2]]) == [[1,2],[5,7]]"))
    add("code", "roman",
        "Write a Python function roman_to_int(s) that converts a Roman numeral string to an "
        "integer. Reply with one Python code block.",
        runs("assert roman_to_int('III') == 3\nassert roman_to_int('LVIII') == 58\n"
             "assert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('IX') == 9"))
    add("code", "wordfreq",
        "Write a Python function top_words(text, n) that returns the n most frequent words in "
        "text as a list of (word, count) tuples, most frequent first, ties broken "
        "alphabetically. Words are lowercase runs of letters. Reply with one Python code block.",
        runs("assert top_words('the cat and the hat and the bat', 2) == [('the', 3), ('and', 2)]\n"
             "assert top_words('b a b a c', 3) == [('a', 2), ('b', 2), ('c', 1)]\n"
             "assert top_words('', 3) == []"))

    add("tools", "weather", "What's the weather like in Paris right now, in celsius?",
        calls("get_weather", city="paris"), TOOLS)
    add("tools", "flights", "Find me flights from San Francisco (SFO) to New York JFK on "
                            "March 14th, 2027.",
        calls("search_flights", origin="SFO", destination="JFK", date="2027-03-14"), TOOLS)
    add("tools", "email", "Email dana@example.com with the subject 'Quarterly numbers' and tell "
                          "her the report will be ready on Friday.",
        calls("send_email", to=r"dana@example\.com", subject="quarterly", body="friday"), TOOLS)
    add("tools", "sql", "How many orders did the customer 'acme' place? Query the database.",
        calls("run_sql", query=r"count.*orders.*acme|orders.*acme"), TOOLS)
    add("tools", "no-call", "What is 2 + 2? Just answer; you do not need any tool for this.",
        lambda r: not r["tool_calls"] and bool(re.search(r"\b4\b", r["content"])), TOOLS)

    # A scripted conversation: each turn is scored, and the canned tool result is fed back.
    t.append(dict(cat="agent", name="order-email", tools=TOOLS,
                  messages=[{"role": "user", "content":
                             "Look up the total of order 1042 in the database, then email that "
                             "total to dana@example.com with the subject 'Order 1042'. When the "
                             "email is sent, tell me the total."}],
                  turns=[(calls("run_sql", query=r"1042"), '[{"id": 1042, "total": 318.5}]'),
                         (calls("send_email", to=r"dana@example\.com", body=r"318\.50?"),
                          '{"status": "sent"}'),
                         (lambda r: not r["tool_calls"] and bool(re.search(r"318\.50?", r["content"])),
                          None)]))

    src, want = module_source("load_config"), module_source("read_settings")
    add("copy", "rename",
        "Rename the function load_config to read_settings everywhere in this file. Change "
        "nothing else. Reply with the complete file in one Python code block.\n\n```python\n" +
        src + "```",
        lambda r: norm_lines(code_block(r["content"])) == norm_lines(want))

    def json_same(r):
        try:
            return json.loads(code_block(r["content"])) == records("pending", "active")
        except ValueError:
            return False
    add("copy", "json-edit",
        "In this JSON array, change the status of every record that is \"pending\" to "
        "\"active\". Change nothing else. Reply with the complete array in one code block.\n\n"
        "```json\n" + json.dumps(records(), indent=1) + "\n```", json_same)
    add("copy", "verbatim",
        "Repeat the following paragraph exactly, word for word, then add one closing sentence "
        "of your own on a new line.\n\n" + PARAGRAPH,
        lambda r: " ".join(PARAGRAPH.split()) in " ".join(r["content"].split()))

    # A fresh first line a run, so the first pass over each document is cold on any server.
    stamp = f"Document {random.SystemRandom().getrandbits(48):012x}.\n"
    doc, code = ledger(prefill_lines, prefill_lines * 37 // 100)
    doc = stamp + doc
    add("prefill", "ledger", doc + f"\n\nWhat is the access code for station "
        f"{prefill_lines * 37 // 100}? Reply with the number only.", contains(rf"\b{code}\b"))
    # The same document again with another question: a server that keeps prompt prefixes
    # answers this one's first token much sooner. It runs after the first (see run()).
    doc2, code2 = ledger(prefill_lines, prefill_lines * 62 // 100)
    doc2 = stamp + doc2
    add("prefill", "ledger-warm", doc2 + f"\n\nWhat is the access code for station "
        f"{prefill_lines * 62 // 100}? Reply with the number only.", contains(rf"\b{code2}\b"))
    doc, mode = settings(prefill_lines, prefill_lines * 81 // 100)
    doc = stamp + doc
    add("prefill", "settings", doc + f"\n\nWhat is the value of service.node"
        f"{prefill_lines * 81 // 100}.mode? Reply with the value only.",
        contains(re.escape(mode)))

    def prose_ok(r):
        words = r["content"].split()
        tri = list(zip(words, words[1:], words[2:]))
        return len(words) >= 120 and len(set(tri)) >= 0.6 * max(len(tri), 1)
    add("prose", "story", "Write a short story, about 250 words, about a lighthouse keeper who "
                          "finds a message in a bottle.", prose_ok)
    add("prose", "explain", "Explain how vaccines train the immune system, for a curious "
                            "twelve-year-old, in about 250 words.", prose_ok)
    return t


# ------------------------------------------------------------------ the endpoint
def chat(task, temperature, seed, messages=None):
    body = {"model": ARGS.model, "messages": messages or task["messages"],
            "temperature": temperature, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}}
    if task["tools"]:
        body["tools"] = task["tools"]
    if ARGS.effort:
        body["reasoning_effort"] = ARGS.effort
    body.update(EXTRA)
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(ARGS.base_url.rstrip("/") + "/chat/completions",
                                 json.dumps(body).encode(), headers)
    r = dict(content="", reasoning="", tool_calls=[], finish=None, usage={}, ttft=None, chunks=0)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=ARGS.timeout) as resp:
        for raw in resp:
            if time.monotonic() - t0 > ARGS.task_timeout:       # a runaway reply: stop reading
                r["finish"] = "timeout"
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                r["usage"] = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                think = d.get("reasoning_content") or d.get("reasoning") or ""
                if (piece or think or d.get("tool_calls")) and r["ttft"] is None:
                    r["ttft"] = time.monotonic() - t0
                if piece or think or d.get("tool_calls"):
                    r["chunks"] += 1
                r["content"] += piece
                r["reasoning"] += think
                for tc in d.get("tool_calls") or []:
                    i = tc.get("index", 0)
                    while len(r["tool_calls"]) <= i:
                        r["tool_calls"].append({"id": "", "name": "", "arguments": ""})
                    r["tool_calls"][i]["id"] = r["tool_calls"][i]["id"] or tc.get("id") or ""
                    f = tc.get("function") or {}
                    r["tool_calls"][i]["name"] += f.get("name") or ""
                    r["tool_calls"][i]["arguments"] += f.get("arguments") or ""
                if ch.get("finish_reason"):
                    r["finish"] = ch["finish_reason"]
    r["seconds"] = time.monotonic() - t0
    r["ttft"] = r["ttft"] if r["ttft"] is not None else r["seconds"]
    r["out_tokens"] = r["usage"].get("completion_tokens") or r["chunks"]
    r["in_tokens"] = r["usage"].get("prompt_tokens") or 0
    return r


METRICS = ()        # --metric-names: decode steps, decode seconds, drafts proposed, drafts accepted


def metrics():
    if not ARGS.metrics_url:
        return None
    text = urllib.request.urlopen(ARGS.metrics_url, timeout=10).read().decode()
    return {k: sum(float(x) for x in re.findall(r"^\S*" + k + r"(?:\{[^}]*\})?\s+([0-9.e+-]+)",
                                                 text, re.M)) for k in METRICS}


# ------------------------------------------------------------------ the run
def one(task, temperature, seed):
    """One task, or every turn of a scripted conversation: the replies merged into one row."""
    try:
        if "turns" not in task:
            r = chat(task, temperature, seed)
            ok = task["check"](r)
        else:
            messages, parts, ok = list(task["messages"]), [], True
            for check, result in task["turns"]:
                p = chat(task, temperature, seed, messages)
                parts.append(p)
                if not check(p):
                    ok = False
                    break
                if result is None:
                    break
                messages.append({"role": "assistant", "content": p["content"] or None, "tool_calls": [
                    {"id": c["id"] or f"call_{k}", "type": "function",
                     "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for k, c in enumerate(p["tool_calls"])]})
                for k, c in enumerate(p["tool_calls"]):
                    messages.append({"role": "tool", "tool_call_id": c["id"] or f"call_{k}",
                                     "content": result})
            r = dict(parts[-1])
            r.update(content="\n---\n".join(p["content"] for p in parts),
                     tool_calls=[c for p in parts for c in p["tool_calls"]],
                     seconds=sum(p["seconds"] for p in parts), ttft=sum(p["ttft"] for p in parts),
                     out_tokens=sum(p["out_tokens"] for p in parts),
                     in_tokens=sum(p["in_tokens"] for p in parts), turns_done=len(parts))
    except Exception as e:                              # one failed request is a failed task
        r = dict(content="", reasoning="", tool_calls=[], finish="error", usage={}, ttft=0,
                 seconds=0, out_tokens=0, in_tokens=0, error=str(e)[:200])
        ok = False
    r.update(cat=task["cat"], name=task["name"], seed=seed, temperature=temperature, ok=ok,
             cut=bool(ok is False and r["finish"] in ("length", "timeout")),
             failed_request=bool(ok is False and r["finish"] == "error"))
    return r


def run(temperature, seeds, todo):
    before, t0 = metrics(), time.monotonic()
    jobs = [(task, seed) for seed in seeds for task in todo]
    # The warm-prefix task must follow its cold twin, so it waits for the rest.
    late = [j for j in jobs if j[0]["name"].endswith("-warm")]
    early = [j for j in jobs if j not in late]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max(ARGS.concurrency, 1)) as pool:
        for batch in (early, late):
            for r in pool.map(lambda j: one(j[0], temperature, j[1]), batch):
                rows.append(r)
                if ARGS.verbose:
                    mark = ("skip" if r["ok"] is None else "ok" if r["ok"] else "cut" if r["cut"]
                            else "ERR" if r["failed_request"] else "FAIL")
                    print(f"    {r['cat']:8}{r['name']:12}{mark:5}{r['out_tokens']:6} tok "
                          f"{r['seconds']:6.1f} s   first token {r['ttft']:.2f} s", flush=True)
    wall, after = time.monotonic() - t0, metrics()
    return rows, ({k: after[k] - before[k] for k in after} if before else None), wall


def summarise(rows, delta, wall):
    out = {"categories": {}, "wall": wall}
    for cat in dict.fromkeys(r["cat"] for r in rows):
        rs = [r for r in rows if r["cat"] == cat]
        # A cut reply cannot be judged, and a request the server failed says nothing of the model.
        scored = [r for r in rs if r["ok"] is not None and not r["cut"] and not r.get("failed_request")]
        gen = sum(max(r["seconds"] - r["ttft"], 1e-9) for r in rs)
        out["categories"][cat] = dict(
            passed=sum(bool(r["ok"]) for r in scored), scored=len(scored),
            out_tokens=sum(r["out_tokens"] for r in rs), seconds=sum(r["seconds"] for r in rs),
            tok_s=sum(r["out_tokens"] for r in rs) / gen,
            ttft=sum(r["ttft"] for r in rs) / len(rs),
            prompt_tok_s=sum(r["in_tokens"] for r in rs) / max(sum(r["ttft"] for r in rs), 1e-9),
            cut=sum(r["cut"] for r in rs),
            errors=sum(bool(r.get("failed_request")) for r in rs),
            failed=[r["name"] for r in scored if not r["ok"]] + [r["name"] + ":cut" for r in rs if r["cut"]] +
                   [r["name"] + ":server-error" for r in rs if r.get("failed_request")])
    c = out["categories"].values()
    out["passed"], out["scored"] = sum(x["passed"] for x in c), sum(x["scored"] for x in c)
    out["cut"] = sum(x["cut"] for x in c)
    out["errors"] = sum(x["errors"] for x in c)
    cold = [r["ttft"] for r in rows if r["name"] == "ledger"]
    warm = [r["ttft"] for r in rows if r["name"] == "ledger-warm"]
    if cold and warm:
        out["prefix"] = dict(cold=sum(cold) / len(cold), warm=sum(warm) / len(warm))
    out["out_tokens"], out["seconds"] = sum(x["out_tokens"] for x in c), sum(x["seconds"] for x in c)
    if delta and delta[METRICS[0]]:
        st = delta[METRICS[0]]
        out["engine"] = dict(ms_step=1000 * delta[METRICS[1]] / st,
                             accepted_per_step=delta[METRICS[3]] / st,
                             accept=delta[METRICS[3]] / max(delta[METRICS[2]], 1))
    return out


def show(temp, s, base=None):
    print(f"\n  temperature {temp:g}: {s['passed']}/{s['scored']} passed"
          f"{', ' + str(s['cut']) + ' cut off' if s['cut'] else ''}"
          f"{', ' + str(s['errors']) + ' failed by the server' if s.get('errors') else ''}, {s['out_tokens']} output "
          f"tokens in {s['wall']:.0f} s ({s['out_tokens'] / s['wall']:.0f} tok/s aggregate)" +
          (f"   (earlier run: {base['passed']}/{base['scored']})" if base else ""))
    print("    category   passed   out tok   tok/s   first token   prompt tok/s   failed")
    for cat, c in s["categories"].items():
        was = ""
        if base and cat in base["categories"]:
            b = base["categories"][cat]
            was = f"   [was {b['passed']}/{b['scored']}, {b['tok_s']:.0f} tok/s]"
        print(f"    {cat:9}  {c['passed']:2}/{c['scored']:<2}   {c['out_tokens']:7}  {c['tok_s']:6.1f}"
              f"   {c['ttft']:8.2f} s   {c['prompt_tok_s']:10.0f}     {', '.join(c['failed'])}{was}")
    if "prefix" in s:
        print(f"    same long prompt again: first token {s['prefix']['cold']:.2f} s cold, "
              f"{s['prefix']['warm']:.2f} s warm")
    if "engine" in s:
        e = s["engine"]
        print(f"    engine: {e['ms_step']:.2f} ms a decode step, {e['accepted_per_step']:.2f} "
              f"drafts accepted a step, {100 * e['accept']:.1f}% of proposals")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--api-key-file", help="a file whose first word of its first line that is not a comment is the key")
    ap.add_argument("--temps", default="0,1", help="temperatures, comma separated (default 0,1)")
    ap.add_argument("--seeds", default="1", help="seeds, comma separated; each repeats every task")
    ap.add_argument("--effort", help="reasoning_effort to send (omitted by default)")
    ap.add_argument("--only", help="categories to run, comma separated")
    ap.add_argument("--prefill-lines", type=int, default=400, help="lines of the long documents (about 20 tokens each)")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--concurrency", type=int, default=1, help="tasks sent at once (default 1)")
    ap.add_argument("--task-timeout", type=float, default=180, help="seconds before a reply still running is abandoned")
    ap.add_argument("--metrics-url", help="optional Prometheus endpoint with decode-step counters")
    ap.add_argument("--metric-names", default="engine_steps_decode_total,engine_step_seconds_decode_total,"
                    "draft_tokens_total,draft_accepted_total",
                    help="counters at --metrics-url: steps, seconds, drafts proposed, drafts accepted")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--no-exec", action="store_true", help="do not run model-written code (code tasks unscored)")
    ap.add_argument("--out", help="write the run as JSON")
    ap.add_argument("--compare", help="an earlier --out file to print beside this run")
    ap.add_argument("--label", default="")
    ap.add_argument("-v", "--verbose", action="store_true")
    ARGS = ap.parse_args()
    EXTRA = json.loads(ARGS.extra)
    METRICS = tuple(ARGS.metric_names.split(","))
    KEY = os.environ.get(ARGS.api_key_env, "")
    if ARGS.api_key_file:
        with open(ARGS.api_key_file) as f:
            KEY = next(l.split()[0] for l in f if l.strip() and not l.startswith("#"))
    def build():
        todo = tasks(ARGS.prefill_lines)
        return [t for t in todo if not ARGS.only or t["cat"] in ARGS.only.split(",")]
    todo = build()
    seeds = [int(s) for s in ARGS.seeds.split(",")]
    earlier = json.load(open(ARGS.compare))["summary"] if ARGS.compare else {}
    print(f"usecase_bench {ARGS.label}: {ARGS.model} at {ARGS.base_url}, {len(todo)} tasks, "
          f"seeds {ARGS.seeds}")
    result = {"label": ARGS.label, "model": ARGS.model, "summary": {}, "rows": []}
    for temp in [float(x) for x in ARGS.temps.split(",")]:
        rows, delta, wall = run(temp, seeds, build())
        s = summarise(rows, delta, wall)
        show(temp, s, earlier.get(f"{temp:g}"))
        result["summary"][f"{temp:g}"] = s
        result["rows"] += rows
    if ARGS.out:
        with open(ARGS.out, "w") as f:
            json.dump(result, f, indent=1)
