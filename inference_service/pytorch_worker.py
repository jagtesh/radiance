"""Persistent tensor owner. Private newline-JSON pipes, never an HTTP server."""
import argparse
import importlib
import json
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
    # Reserve the protocol pipe, then send Python AND native stdout diagnostics
    # to stderr before importing GPU libraries. They must never corrupt responses.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        workflow = importlib.import_module(config["workflow"])
        workflow = workflow.Workflow(config["worker"])
        protocol.write(json.dumps({"ready": True}) + "\n")
        for line in sys.stdin:
            body = json.loads(line)
            image = workflow.generate(ImageRequest(**body))
            protocol.write(json.dumps({"b64_json": image}) + "\n")
    except Exception:
        traceback.print_exc()
        protocol.write(json.dumps({"error": "PyTorch workflow failed; inspect service logs"}) + "\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
