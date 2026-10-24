"""Persistent tensor owner. Private newline-JSON pipes, never an HTTP server."""
import argparse
import importlib
import json
import logging
import os
import sys
import traceback

from .config import load
from .image_requests import ImageRequest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load(args.config)
    if not config.get("enabled", True):
        raise SystemExit("worker profile is disabled")
    # Reserve the protocol pipe, then send Python AND native stdout diagnostics
    # to stderr before importing GPU libraries. They must never corrupt responses.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Prefer losing a large private tensor worker over its lightweight router
    # or unrelated host services under memory pressure. This applies to this
    # worker (and its descendants), never to the router process.
    score = config["worker"].get("oom_score_adj", 500)
    with open("/proc/self/oom_score_adj", "w") as adjustment:
        adjustment.write(str(score))
    try:
        module = importlib.import_module(config["workflow"])
        workflow = module.Workflow(config["worker"])
        protocol.write(json.dumps({"ready": True}) + "\n")
        for line in sys.stdin:
            body = json.loads(line)
            request_type = getattr(module, "Request", ImageRequest)
            result = workflow.generate(request_type(**body))
            if isinstance(result, str):
                result = {"b64_json": result}
            protocol.write(json.dumps(result) + "\n")
    except Exception:
        traceback.print_exc()
        protocol.write(json.dumps({"error": "PyTorch workflow failed; inspect service logs"}) + "\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
