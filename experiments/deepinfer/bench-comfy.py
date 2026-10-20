#!/usr/bin/env python3
"""Measure existing Qwen diffusion configuration, optionally under Radiance load.

No service changes. Default --inspect-only does not enqueue inference. The saved template
currently has REMOTE TEXT ENCODING but LOCAL VAE: execution requires an explicit override.
"""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = '/code/ComfyUI/user/default/workflows/Qwen-Image-2.1-Clean-Template.json'
NEUTRAL = ('A ceramic blue cup beside a closed notebook on a plain wooden desk, '
           'soft morning daylight, simple photographic composition.')


def http(base, path, body=None, timeout=30):
    request = urllib.request.Request(base.rstrip('/') + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def from_template(path):
    """Translate this specific existing subgraph; reject changes instead of guessing wiring."""
    document = json.loads(path.read_text())
    subgraphs = document.get('definitions', {}).get('subgraphs', [])
    candidates = [s for s in subgraphs if any(n['type'] == 'TextEncodeQwenImage21Remote'
                                            for n in s.get('nodes', []))]
    if len(candidates) != 1:
        raise ValueError('Expected exactly one existing Qwen remote-encoder subgraph')
    sub = candidates[0]
    outer = next(n for n in document['nodes'] if n['type'] == sub['id'])
    settings = dict(zip((i['name'] for i in sub['inputs']), outer['widgets_values']))
    by_type = {n['type']: n for n in sub['nodes']}
    expected = {'UnetLoaderGGUF', 'TextEncodeQwenImage21Remote', 'VAELoader',
                'EmptyLatentImage', 'VAEDecodeTiled', 'KSampler'}
    if set(by_type) != expected or len(sub['nodes']) != len(expected):
        raise ValueError('Saved Qwen subgraph changed; inspect and update the explicit translator')
    if len(settings) != len(sub['inputs']):
        raise ValueError('Subgraph widgets do not match its input settings')
    def node(kind, inputs):
        return {'class_type': kind, 'inputs': inputs}
    def ref(kind, slot=0):
        return [str(by_type[kind]['id']), slot]
    graph = {}
    def put(kind, inputs):
        graph[str(by_type[kind]['id'])] = node(kind, inputs)
    put('UnetLoaderGGUF', {'unet_name': settings['unet_name']})
    put('TextEncodeQwenImage21Remote', {'prompt': NEUTRAL, 'negative_prompt': '',
        'resolution': by_type['TextEncodeQwenImage21Remote']['widgets_values'][2]})
    put('VAELoader', {'vae_name': settings['vae_name']})
    put('EmptyLatentImage', {'width': settings['width'], 'height': settings['height'],
        'batch_size': by_type['EmptyLatentImage']['widgets_values'][2]})
    put('KSampler', {'model': ref('UnetLoaderGGUF'), 'positive': ref('TextEncodeQwenImage21Remote'),
        'negative': ref('TextEncodeQwenImage21Remote', 1), 'latent_image': ref('EmptyLatentImage'),
        'seed': 42, 'steps': settings['steps'], 'cfg': settings['cfg'],
        'sampler_name': settings['scheduler'], 'scheduler': settings['scheduler_1'],
        'denoise': by_type['KSampler']['widgets_values'][-1]})
    tiled = by_type['VAEDecodeTiled']['widgets_values']
    put('VAEDecodeTiled', dict(samples=ref('KSampler'), vae=ref('VAELoader'),
        **dict(zip(('tile_size', 'overlap', 'temporal_size', 'temporal_overlap'), tiled))))
    # Native SaveImage produces the template's PNG/8-bit/sRGB output without a frontend-only
    # dynamic-combo widget serialization. All model/encoder/latent/sampler/VAE nodes are retained.
    graph['benchmark_output'] = node('SaveImage', {'images': ref('VAEDecodeTiled'),
                                                  'filename_prefix': 'deepinfer-benchmark'})
    return graph


def inspect(graph):
    classes = sorted(n['class_type'] for n in graph.values())
    remote_vae = [c for c in classes if 'vae' in c.lower() and
                  any(k in c.lower() for k in ('remote', 'mac', 'offload'))]
    return {'node_classes': classes, 'remote_vae_candidates': remote_vae,
        'local_vae_nodes': [c for c in classes if c in ('VAELoader', 'VAEDecode', 'VAEDecodeTiled')],
        'remote_text_encoder': 'TextEncodeQwenImage21Remote' in classes,
        'note': 'Names indicate wiring only; remote VAE correctness must be independently verified.'}


def neutralize(graph, seed, nonce):
    graph = json.loads(json.dumps(graph))
    for node in graph.values():
        inputs = node.get('inputs', {})
        for key in ('text', 'prompt', 'positive_prompt'):
            if isinstance(inputs.get(key), str):
                inputs[key] = NEUTRAL + ' Scene reference ' + nonce + '.'
        for key in ('negative_prompt',):
            if isinstance(inputs.get(key), str):
                inputs[key] = ''
        for key in ('seed', 'noise_seed'):
            if isinstance(inputs.get(key), int):
                inputs[key] = seed
        if 'filename_prefix' in inputs:
            inputs['filename_prefix'] = 'deepinfer-benchmark/' + nonce
    return graph


def timestamps(item):
    messages = item.get('status', {}).get('messages', [])
    stamps = {}
    for kind, data in messages:
        if isinstance(data, dict) and isinstance(data.get('timestamp'), (int, float)):
            stamps[kind] = data['timestamp'] / 1000
    return stamps


def execute(args, graph, idx, out, stop):
    queue = http(args.base, '/queue')
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('Existing ComfyUI work detected; no benchmark job submitted')
    nonce = uuid.uuid4().hex[:12] + '-' + str(idx)
    graph = neutralize(graph, 42 + idx, nonce)
    began = time.monotonic()
    submit_epoch = time.time()
    accepted = http(args.base, '/prompt', {'prompt': graph, 'client_id': 'deepinfer-' + nonce})
    prompt_id = accepted.get('prompt_id')
    if not prompt_id or accepted.get('node_errors'):
        raise RuntimeError('ComfyUI rejected benchmark graph; inspect node compatibility')
    deadline = began + args.timeout
    while time.monotonic() < deadline:
        history = http(args.base, '/history/' + prompt_id)
        if prompt_id in history:
            item = history[prompt_id]
            stamps = timestamps(item)
            start = stamps.get('execution_start')
            finish = stamps.get('execution_success', stamps.get('execution_error'))
            ok = item.get('status', {}).get('status_str') == 'success'
            record = {'index': idx, 'ok': ok, 'prompt_id': prompt_id,
                'client_started_monotonic_s': began, 'client_finished_monotonic_s': time.monotonic(),
                'seed': 42 + idx, 'end_to_end_s': time.monotonic() - began,
                'queue_s': max(0, start - submit_epoch) if start else None,
                'execution_s': finish - start if start and finish else None,
                'node_classes': inspect(graph)['node_classes'],
                'graph_sha256': hashlib.sha256(json.dumps(graph, sort_keys=True).encode()).hexdigest(),
                'execution_includes': 'Model loading, remote encoder work, sampling, VAE decode and saving; no separate denoising timer.',
                'time_note': 'Queue uses host/server epoch clocks; end-to-end includes polling granularity.',
                'output_images': sum(len(v.get('images', [])) for v in item.get('outputs', {}).values())}
            if not ok:
                record['error_types'] = [m[0] for m in item.get('status', {}).get('messages', [])
                                         if 'error' in m[0] or 'interrupt' in m[0]]
            save(out / ('comfy-%02d.json' % idx), record)
            return record
        time.sleep(args.poll_seconds)
    # Never delete or interrupt another user's queued work; leave our job identifiable by id.
    save(out / ('comfy-%02d.json' % idx), {'index': idx, 'ok': False,
        'prompt_id': prompt_id, 'error': 'Timed out; benchmark job may still be running'})
    raise TimeoutError('ComfyUI benchmark timed out; its prompt id is saved')


def llm_load(args, out, stop):
    spec = importlib.util.spec_from_file_location('radiance_bench', HERE / 'bench.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    text = args.llm_text
    rows = []
    began = time.monotonic()
    try:
        while not stop.is_set():
            reuse_prefix = getattr(args, 'llm_reuse_prefix', False)
            prefix = 'Shared repeated load.\n' if reuse_prefix else 'Unique load request %d.\n' % len(rows)
            body = {'prompt': prefix + text,
                'n_predict': args.llm_output_tokens, 'temperature': 0, 'seed': 42,
                'ignore_eos': True, 'stream': True, 'cache_prompt': True,
                'top_k': 20, 'top_p': .95}
            request_started = time.monotonic()
            row = bench.request(args.llm_base, body, 'comfy-shared', len(rows))
            row['prefix_reuse_workload'] = reuse_prefix
            row['cold_first_llm_request'] = len(rows) == 0
            row['client_started_monotonic_s'] = request_started
            row['client_finished_monotonic_s'] = time.monotonic()
            rows.append(row)
            with (out / 'llm-requests.jsonl').open('a') as target:
                target.write(json.dumps(row) + '\n')
            if not row['ok']:
                break
    finally:
        good = [r for r in rows if r['ok']]
        first = [r['ttft_ms'] for r in good if r['ttft_ms'] is not None]
        elapsed = time.monotonic() - began
        tokens = sum(r.get('timings', {}).get('predicted_n', len(r.get('tokens', []))) for r in good)
        summary = {'requests': len(rows), 'successful_requests': len(good),
            'wall_s': elapsed, 'output_tokens': tokens,
            'aggregate_output_tps': tokens / elapsed if elapsed > 0 else None,
            'ttft_median_ms': statistics.median(first) if first else None,
            'cold_first_request': rows[0] if rows else None,
            'warm_ttft_median_ms': statistics.median([r['ttft_ms'] for r in good if r['index'] > 0 and r['ttft_ms'] is not None]) if any(r['index'] > 0 and r['ttft_ms'] is not None for r in good) else None,
            'request_median_s': statistics.median([r['elapsed_s'] for r in good]) if good else None,
            'note': 'Repeated sequential LLM requests until diffusion finishes; final request may finish afterward.'}
        save(out / 'llm-summary.json', summary)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8188')
    parser.add_argument('--template', type=Path, default=Path(DEFAULT_TEMPLATE))
    parser.add_argument('--api-graph', type=Path, help='Existing compatible API graph, not a frontend workflow')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='Actually enqueue neutral diffusion jobs')
    parser.add_argument('--allow-template-local-vae', action='store_true',
                        help='Explicitly allow the saved template local VAE; changes the helper-offloaded assumption')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=1200)
    parser.add_argument('--poll-seconds', type=float, default=.25)
    parser.add_argument('--with-llm', action='store_true')
    parser.add_argument('--llm-base', default='http://127.0.0.1:8080')
    parser.add_argument('--llm-reuse-prefix', action='store_true', help='Repeat an identical prompt to measure prefix/draft snapshot reuse')
    parser.add_argument('--llm-kind', choices=('prose', 'code', 'json'), default='prose')
    parser.add_argument('--llm-prompt-tokens', type=int, default=1024)
    parser.add_argument('--llm-output-tokens', type=int, default=128)
    args = parser.parse_args()
    if args.repeats < 1 or args.poll_seconds <= 0:
        parser.error('repeats and poll-seconds must be positive')
    graph = json.loads(args.api_graph.read_text()) if args.api_graph else from_template(args.template)
    if 'prompt' in graph and isinstance(graph['prompt'], dict):
        graph = graph['prompt']
    args.out.mkdir(parents=True, exist_ok=True)
    info = inspect(graph)
    save(args.out / 'workflow-inspection.json', info)
    print(json.dumps(info), flush=True)
    if not args.run:
        return
    if info['local_vae_nodes'] and not args.allow_template_local_vae:
        raise RuntimeError('Existing workflow uses local VAE; helper-offloaded benchmark is blocked. '
                           'Supply the actual remote-VAE API graph or explicitly allow local VAE.')
    if args.with_llm:
        # Calibrate before diffusion so tokenization cannot accidentally warm/load the GPU mid-job.
        http(args.llm_base, '/health')
        spec = importlib.util.spec_from_file_location('radiance_bench_prepare', HERE / 'bench.py')
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        args.llm_text = bench.workload(args.llm_base, args.llm_kind, args.llm_prompt_tokens, 'comfy-shared')
        save(args.out / 'llm-workload.json', {'kind': args.llm_kind,
            'prompt_tokens_target': args.llm_prompt_tokens, 'output_tokens': args.llm_output_tokens,
            'reuse_prefix': args.llm_reuse_prefix, 'text_sha256': hashlib.sha256(args.llm_text.encode()).hexdigest(),
            'initial_generation_warmup': False})
    stop = threading.Event()
    rows = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    load = pool.submit(llm_load, args, args.out, stop) if args.with_llm else None
    try:
        for idx in range(args.repeats):
            rows.append(execute(args, graph, idx, args.out, stop))
            if not rows[-1]['ok']:
                break
    finally:
        stop.set()
        load_error = None
        llm_rows = []
        if load:
            try:
                llm_rows = load.result()
            except Exception as exc:
                load_error = type(exc).__name__
        pool.shutdown(wait=True)
        good = [r for r in rows if r['ok']]
        overlap = []
        for row in rows:
            begin = row['client_started_monotonic_s']
            end = row['client_finished_monotonic_s']
            intersect = [max(0.0, min(end, r['client_finished_monotonic_s']) -
                             max(begin, r['client_started_monotonic_s'])) for r in llm_rows]
            matching = [r for r, duration in zip(llm_rows, intersect) if duration > 0]
            streamed_tokens = sum(event.get('token_count', 0) for r in matching
                for event in r.get('events', [])
                if begin <= r['client_started_monotonic_s'] + event['at_ms'] / 1000 <= end)
            overlap.append({'index': row['index'], 'overlapping_llm_requests': len(matching),
                'llm_request_indices': [r['index'] for r in matching],
                'llm_streamed_tokens_during_image_interval': streamed_tokens,
                'draft_proposed_in_intersecting_complete_requests': sum(r.get('timings', {}).get('draft_n', 0) for r in matching),
                'draft_accepted_in_intersecting_complete_requests': sum(r.get('timings', {}).get('draft_n_accepted', 0) for r in matching),
                'overlap_s': sum(intersect), 'client_interval_s': end - begin,
                'overlap_fraction': sum(intersect) / (end - begin) if end > begin else 0,
                'acceptance_note': 'Whole intersecting request totals, not acceptance localized to the image interval.'})
        load_ok = not args.with_llm or (not load_error and llm_rows and
                  all(r['ok'] for r in llm_rows) and all(r['overlapping_llm_requests'] > 0 for r in overlap))
        summary = {'ok': bool(len(good) == args.repeats and load_ok), 'requested_runs': args.repeats,
            'successful_runs': len(good), 'with_llm': args.with_llm,
            'vae_mode': 'local' if info['local_vae_nodes'] else 'verify supplied API graph',
            'cold_first_run_saved_separately': True,
            'end_to_end_median_s': statistics.median([r['end_to_end_s'] for r in good]) if good else None,
            'execution_median_s': statistics.median([r['execution_s'] for r in good if r['execution_s'] is not None])
                if any(r['execution_s'] is not None for r in good) else None,
            'llm_load_error': load_error,
            'llm_diffusion_overlap': overlap if args.with_llm else [],
            'note': 'Use individual runs for cold/warm comparisons; small samples do not establish p95.'}
        save(args.out / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
    if not summary['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
