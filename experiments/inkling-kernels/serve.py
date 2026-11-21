"""Measure Inkling through the manager and emit one JSON record per request."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import manager_client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    manager_client.add_arguments(parser)
    args = parser.parse_args()
    client = manager_client.from_args(args)
    prompt = (
        "Read the archive. The lighthouse is named Saffron. "
        + "The daily report listed cloud cover and wave heights. " * 450
        + "Write a numbered list of 200 distinct short sentences about this lighthouse. "
        "Include its name in each sentence."
    )
    body = {
        "model": "radiance-inkling-2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 42,
        "max_tokens": 512,
        "reasoning_effort": "none",
    }
    for label in ("cold", "prime", "warm-1", "warm-2"):
        body["cache_prompt"] = label != "cold"
        status, raw = client.post("/v1/chat/completions", body, timeout=600)
        if status != 200:
            raise SystemExit(f"HTTP {status}: {raw[:300]!r}")
        response = json.loads(raw)
        choice = response["choices"][0]
        digest = hashlib.sha256(json.dumps(choice["message"], sort_keys=True).encode()).hexdigest()
        timings = response["timings"]
        print(json.dumps({"run": label, "finish": choice["finish_reason"], "message_sha256": digest,
                          "usage": response["usage"], "timings": timings}), flush=True)
        if timings["predicted_n"] != 512:
            raise SystemExit("Generation ended before the fixed-length timing window")
        if label == "cold" and timings["cache_n"]:
            raise SystemExit("The cold sample reused a prefix")
        if label.startswith("warm") and timings["cache_n"] < 4900:
            raise SystemExit("The warm sample did not reuse the benchmark prefix")


if __name__ == "__main__":
    main()
