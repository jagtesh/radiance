"""Measure Inkling through the manager and emit one JSON record per request."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import manager_client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    manager_client.add_arguments(parser)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--require-draft", action="store_true",
                        help="Fail if the worker does not propose and accept draft tokens")
    parser.add_argument("--lighthouse", default="Saffron")
    parser.add_argument("--workload", choices=("list", "copy"), default="list")
    args = parser.parse_args()
    client = manager_client.from_args(args)
    prompt = (
        f"Read the archive. The lighthouse is named {args.lighthouse}. "
        + "The daily report listed cloud cover and wave heights. " * 450
        + "Write a numbered list of 200 distinct short sentences about this lighthouse. "
        "Include its name in each sentence."
    )
    body = {
        "model": "radiance-inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "seed": 42,
        "max_tokens": 512,
        "reasoning_effort": "none",
    }
    path = "/v1/chat/completions"
    if args.workload == "copy":
        records = "".join(f"Audit row {i:03d}: reading {(i * 271) % 997:03d} units.\n"
                          for i in range(350))
        prefix = records[:records.index("Audit row 003")]
        body["prompt"] = ("Transcribe the following ledger exactly, in order.\n<ledger>\n"
                          + records + "</ledger>\nExact transcription:\n" + prefix)
        del body["messages"]
        path = "/v1/completions"
    for label in ("cold", "prime", "warm-1", "warm-2"):
        body["cache_prompt"] = label != "cold"
        status, raw = client.post(path, body, timeout=600)
        if status != 200:
            raise SystemExit(f"HTTP {status}: {raw[:300]!r}")
        response = json.loads(raw)
        choice = response["choices"][0]
        output = choice.get("message", choice.get("text"))
        digest = hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
        timings = response["timings"]
        record = {"run": label, "finish": choice["finish_reason"], "message_sha256": digest,
                  "usage": response["usage"], "timings": timings}
        if args.workload == "copy":
            copied = os.path.commonprefix((output, records[len(prefix):]))
            record["copied_characters"] = len(copied)
            record["output_characters"] = len(output)
        print(json.dumps(record), flush=True)
        if args.require_draft and not 0 < timings.get("draft_n_accepted", 0) <= timings.get("draft_n", 0):
            raise SystemExit("Worker returned no verified draft tokens")
        if timings["predicted_n"] != 512:
            raise SystemExit("Generation ended before the fixed-length timing window")
        if label == "cold" and timings["cache_n"]:
            raise SystemExit("The cold sample reused a prefix")
        if label.startswith("warm") and timings["cache_n"] < response["usage"]["prompt_tokens"] - 128:
            raise SystemExit("The warm sample did not reuse the benchmark prefix")


if __name__ == "__main__":
    main()
