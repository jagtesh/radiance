"""C4 (en, validation shard 0) -> calib.jsonl: 128 samples of 2048 tokens, GPTQ's usual calibration
set, disjoint from the wikitext-2 KL corpus. Documents are taken in file order and concatenated with
a blank line between them; each sample is a consecutive 2048-token window of that stream."""
import gzip, json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
N, L = 128, 2048
ids = []
with gzip.open(sys.argv[2], "rt", encoding="utf-8") as f:
    for line in f:
        ids += tok.encode(json.loads(line)["text"] + "\n\n", add_special_tokens=False).ids
        if len(ids) >= N * L: break
with open("calib.jsonl", "w") as out:
    for i in range(N):
        out.write(json.dumps({"prompt": tok.decode(ids[i * L:(i + 1) * L]), "source": "c4"}, ensure_ascii=False) + "\n")
print(f"{N} samples of {L} tokens from {len(ids)} tokens")
