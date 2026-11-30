#!/usr/bin/env python3
"""texts.py PORT OUT.json [TEMP SEED] -- the eight fixed prompts' completions (256 tokens), saved
with their token ids where the server returns them, to compare runs by where they first differ."""
import sys, json, urllib.request
port, out = sys.argv[1], sys.argv[2]
temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
P = ["Write a short story about a lighthouse keeper who finds a message in a bottle.",
     "Explain how a binary search tree works and write an insert function in Python.",
     "Describe the causes and consequences of the fall of the Western Roman Empire.",
     "Write a C function that reverses a singly linked list, and explain each step.",
     "Give a detailed recipe for sourdough bread, including timings and temperatures.",
     "Compare TCP and UDP: reliability, ordering, overhead, and typical uses.",
     "Write a product description for a solar-powered camping lantern.",
     "Explain the theory of plate tectonics to a curious twelve-year-old."]
res = []
for p in P:
    body = json.dumps({"prompt": "User: " + p + "\nAssistant:", "n_predict": 256, "temperature": temp, "seed": seed,
                       "cache_prompt": False, "draft_ngram_tokens": 0, "return_tokens": True}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', body, {'Content-Type': 'application/json'}), timeout=600))
    res.append({"content": r.get("content", ""), "tokens": r.get("tokens")})
json.dump(res, open(out, "w"))
print(out, sum(len(x["content"]) for x in res), "chars")
