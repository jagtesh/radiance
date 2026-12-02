import sys, json, hashlib, urllib.request, re
port, temp = sys.argv[1], float(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(',')]
model = sys.argv[4] if len(sys.argv) > 4 else None   # a served name, e.g. a LoRA adapter's
P = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
     "Explain how a binary search tree works and write an insert function in Python.",
     "Describe the causes and consequences of the fall of the Western Roman Empire.",
     "Write a C function that reverses a singly linked list, and explain each step.",
     "Give a detailed recipe for sourdough bread, including timings and temperatures.",
     "Compare TCP and UDP: reliability, ordering, overhead, and typical uses.",
     "Write a product description for a solar-powered camping lantern.",
     "Explain the theory of plate tectonics to a curious twelve-year-old."]
def metrics():
    t = urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics').read().decode(); o = {}
    for k in ('engine_steps_decode_total', 'engine_step_seconds_decode_total', 'draft_tokens_total', 'draft_accepted_total'):
        m = re.findall(r'^\S*' + k + r'(?:\{[^}]*\})?\s+([0-9.e+-]+)', t, re.M); o[k] = sum(float(x) for x in m)
    return o
a = metrics(); h = hashlib.sha256(); toks = 0
for s in seeds:
    for p in P:
        req = {"prompt": "User: " + p + "\nAssistant:", "n_predict": 256, "temperature": temp, "seed": s,
               "cache_prompt": False, "draft_ngram_tokens": 0}
        if model: req["model"] = model
        body = json.dumps(req).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=300))
        h.update(r['content'].encode()); toks += r.get('tokens_predicted', 0)
b = metrics(); d = {k: b[k] - a[k] for k in a}
st = d['engine_steps_decode_total']
print(f"tok/step {toks/st:.3f}  accept {100*d['draft_accepted_total']/max(d['draft_tokens_total'],1):.1f}% ({d['draft_accepted_total']:.0f}/{d['draft_tokens_total']:.0f})  ms/step {1000*d['engine_step_seconds_decode_total']/st:.2f}  tok/s {toks/d['engine_step_seconds_decode_total']:.1f}  steps {st:.0f} toks {toks}  hash {h.hexdigest()[:12]}")
