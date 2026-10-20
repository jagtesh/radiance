#!/usr/bin/env python3
"""Matched prose-only reference for the simultaneous ComfyUI LLM load."""
import argparse
import importlib.util
import json
from pathlib import Path
import threading

HERE = Path(__file__).resolve().parent


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=30)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('seconds must be positive')
    bench = module('reference_bench', 'bench.py')
    comfy = module('reference_comfy', 'bench-comfy.py')
    args.out.mkdir(parents=True, exist_ok=True)
    queue = bench.http('http://127.0.0.1:8188', '/queue')
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI must be idle for the reference')
    args.llm_base = 'http://127.0.0.1:8000'
    if bench.http(args.llm_base, '/health').get('in_flight'):
        raise RuntimeError('Radiance has existing work')
    args.llm_output_tokens = 128
    args.llm_text = bench.workload(args.llm_base, 'prose', 2048, 'comfy-shared')
    bench.save(args.out / 'host-before.json', bench.metadata())
    bench.save(args.out / 'invocation.json', {
        'duration_s': args.seconds, 'prompt_tokens_target': 2048,
        'output_tokens': 128, 'workload': 'Exact llm_load helper used in radiance-active',
        'note': 'Sequential post-coexistence reference; ComfyUI process present but idle. Not randomized or a thermal-control experiment.'})
    stop = threading.Event()
    timer = threading.Timer(args.seconds, stop.set)
    timer.start()
    try:
        rows = comfy.llm_load(args, args.out, stop)
    finally:
        stop.set()
        timer.cancel()
    summary_path = args.out / 'llm-summary.json'
    summary = json.loads(summary_path.read_text())
    summary['note'] = 'Sequential matched reference for the requested idle-diffusion duration; final request completes after the timer.'
    bench.save(summary_path, summary)
    bench.save(args.out / 'host-after.json', bench.metadata())
    if not rows or not all(row['ok'] for row in rows):
        raise RuntimeError('Reference load failed; inspect raw records')


if __name__ == '__main__':
    main()
