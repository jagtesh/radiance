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
    if config.get('dynamic_gpu_policy'):
        from .image_budget import reservation, idle_config, IDLE_PROFILE
        policy = json.loads(open(config['dynamic_gpu_policy']).read())
        selected = os.environ.get('RADIANCE_LORA_PROFILE', config['worker'].get('default_lora_profile'))
        if selected == IDLE_PROFILE:
            config = idle_config(config)
        pixels = int(os.environ['RADIANCE_IMAGE_PIXELS']) if 'RADIANCE_IMAGE_PIXELS' in os.environ else None
        details = reservation(policy, config, selected, pixels)
        acquired = int(os.environ['RADIANCE_GPU_BUDGET_MIB'])
        if acquired < details['reservation_mib']:
            raise ValueError('worker reservation was not acquired before loading')
        config['worker']['max_torch_vram_gib'] = details.get('allocator_cap_mib', acquired - 512) / 1024
        if selected is not None:
            config['worker']['default_lora_profile'] = selected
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
            import torch
            cuda = torch.cuda.is_available()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            result = workflow.generate(request_type(**body))
            metrics = {'allocated_bytes': torch.cuda.max_memory_allocated() if cuda else None,
                'reserved_bytes': torch.cuda.max_memory_reserved() if cuda else None, 'lora_profile': body.get('lora_profile'),
                'width': body.get('width'), 'height': body.get('height')}
            print('GPU_WORKLOAD_PEAK ' + json.dumps(metrics), file=sys.stderr, flush=True)
            if isinstance(result, str):
                result = {"b64_json": result}
            result['_gpu_peak'] = metrics
            protocol.write(json.dumps(result) + "\n")
    except Exception:
        traceback.print_exc()
        protocol.write(json.dumps({"error": "PyTorch workflow failed; inspect service logs"}) + "\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
