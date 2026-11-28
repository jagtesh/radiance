"""wikitext-2-raw test -> 512-token chunks for both engines.

Tokenises the whole test file with the model's tokenizer.json (no special tokens added, as
llama-perplexity does for a model without a BOS), cuts consecutive 512-token chunks, keeps the first
N whose decoded text re-encodes to the same ids, and writes:
  corpus.jsonl   {"prompt", "score_from": 256, "source": "wikitext2"} a chunk, for radiance --kld-*
  chunks.json    the kept chunk indices and their ids, to check llama.cpp's tokens against
"""
import json, sys
from tokenizers import Tokenizer

tok_path, text_path, n_chunks = sys.argv[1], sys.argv[2], int(sys.argv[3])
CTX = 512
tok = Tokenizer.from_file(tok_path)
text = open(text_path, encoding="utf-8").read()
ids = tok.encode(text, add_special_tokens=False).ids
total = len(ids) // CTX
print(f"{len(ids)} tokens, {total} chunks of {CTX}")
kept, out = [], []
for c in range(total):
    span = ids[c * CTX:(c + 1) * CTX]
    s = tok.decode(span, skip_special_tokens=False)
    if tok.encode(s, add_special_tokens=False).ids != span:
        continue
    kept.append({"chunk": c, "ids": span})
    out.append({"prompt": s, "score_from": CTX // 2, "source": "wikitext2"})
    if len(kept) == n_chunks:
        break
skipped = kept[-1]["chunk"] + 1 - len(kept)
print(f"kept {len(kept)} chunks (first {kept[-1]['chunk'] + 1}, {skipped} skipped: not round-trip exact)")
with open("corpus.jsonl", "w") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
json.dump({"ctx": CTX, "chunks": kept}, open("chunks.json", "w"))
