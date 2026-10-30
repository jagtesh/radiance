#!/usr/bin/env python3
"""Serial, non-disruptive measurements against an already resident Radiance server.

Never loads/unloads models, resets prefix caches, changes services or executes tools.
All inference in this runner is sequential and holds a host-wide advisory GPU lock.
"""
import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
LOCK = Path('/tmp/radiance-gpu-experiments.lock')
COUNTERS = (
    'radiance:engine_steps_decode_total',
    'radiance:engine_step_seconds_decode_total',
    'radiance:engine_steps_prefill_total',
    'radiance:engine_steps_mixed_total',
    'radiance:decode_tokens_total',
    'radiance:draft_tokens_total',
    'radiance:draft_accepted_total',
    'radiance:decode_rows_unspeculated_total',
)
PADDING = (
    'Reference note {i}: A worker receives a bounded queue of tasks. Each task has an id, '
    'a deadline, a retry count and an owner. It records completion before acknowledging '
    'the task. Duplicate ids are ignored, failures are retried with bounded backoff, '
    'and cancellation releases resources. Notes describe separate illustrative cases.\n'
)
TASKS = {
    'code': 'Write a substantial Python module implementing a bounded asynchronous task queue '
            'with retries, cancellation, idempotency, and tests. Explain important choices. '
            'Provide complete code rather than an outline.',
    'prose': 'Explain the engineering tradeoffs of reliable task queues in a detailed technical '
             'essay with concrete examples, failure cases, backpressure and recovery.',
    'thinking': 'Design a correct protocol for a worker that can crash after committing a result '
                'but before acknowledging a task. Analyze duplicate delivery, cancellation races, '
                'leases and recovery; work through adversarial interleavings and propose invariants.',
    'tool': 'Call submit_design with a detailed design for the task queue. Include exactly eight '
            'different failure scenarios in cases, with an explanation and a recovery rule for each.',
}
TOOL = {
    'type': 'function',
    'function': {
        'name': 'submit_design', 'description': 'Record a proposed design without executing it.',
        'strict': True,
        'parameters': {
            'type': 'object',
            'properties': {
                'summary': {'type': 'string'},
                'cases': {'type': 'array', 'minItems': 8, 'maxItems': 8,
                          'items': {'type': 'object', 'properties': {
                              'failure': {'type': 'string'},
                              'explanation': {'type': 'string'},
                              'recovery': {'type': 'string'}},
                              'required': ['failure', 'explanation', 'recovery'],
                              'additionalProperties': False}},
            },
            'required': ['summary', 'cases'], 'additionalProperties': False,
        },
    },
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def sha256(path):
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


class Client:
    def __init__(self, base):
        self.base = base.rstrip('/')
        # This runner only targets loopback; do not send local inference through a proxy.
        if urllib.parse.urlparse(self.base).hostname not in ('127.0.0.1', 'localhost', '::1'):
            raise ValueError('Only a local resident server is supported')
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, route, body=None, text=False):
        req = urllib.request.Request(self.base + route,
            data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(req, timeout=600 if body is not None else 20) as response:
                payload = response.read().decode()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'{route}: HTTP {exc.code}: {exc.read().decode()[:2000]}') from exc
        return payload if text else json.loads(payload)


def parse_metrics(payload):
    values = {}
    for line in payload.splitlines():
        if not line or line.startswith('#'):
            continue
        name = line.split('{', 1)[0].split()[0]
        if name in COUNTERS:
            values[name] = float(line.split()[-1])
    missing = set(COUNTERS) - values.keys()
    if missing:
        raise ValueError('Missing metric counters: ' + ', '.join(sorted(missing)))
    return values


def idle(client):
    info = client.get('/server_info')
    stats = client.get('/stats')
    server = info['server']
    if (server.get('in_flight', 0) or server.get('critic', {}).get('in_flight', 0)
            or stats.get('running', 0) or stats.get('waiting', 0) or stats.get('in_flight', 0)):
        raise RuntimeError('Resident server is busy; refusing to overlap inference')
    return info, stats


def route_summary(graph, verify_rows):
    selected = collections.Counter()
    projections = []
    fused = []
    for op in graph['ops']:
        if op['op'] == 'gemm_mxfp4a8_gated':
            fused.append({'index': op['index'], 'issued': op.get('issued'),
                          'geometry': op['geometry']})
        if not op.get('issued', False):
            continue
        # These are selected device bands, not entries in device_considered.
        if op.get('range_lo', 1) > verify_rows or op.get('range_hi', verify_rows) < verify_rows:
            continue
        band = next((b for b in op.get('bands', []) if b['hi'] >= verify_rows), None)
        if not band or not band.get('device'):
            continue
        kernel = band['device']['kernel']
        selected[kernel] += op.get('count', 1)
        weights = [w['name'] for w in op.get('weights', [])]
        if any('ffn_gate_up.weight' in w or 'ffn_down.weight' in w for w in weights):
            projections.append({'index': op['index'], 'count': op.get('count', 1),
                'geometry': op['geometry'], 'weights': weights, 'kernel': kernel})
    return {'verify_rows': verify_rows, 'declared_model': graph['model'],
        'selected_kernel_counts_at_verify_rows': dict(selected),
        'mlp_projections': projections, 'fused_ops': fused,
        'e1_decision': ('no_fused_op_declared_no_environment_ablation_gain_claim'
                        if not fused else 'requires_isolated_environment_ablation'),
        'evidence_limit': 'Declared issued graph and selected bands, not a timing trace.'}


def fingerprint(base):
    port = str(urllib.parse.urlparse(base).port or 80)
    found = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            argv = (process / 'cmdline').read_bytes().decode().split('\0')
            if not argv or Path(argv[0]).name != 'radiance':
                continue
            if '--port' not in argv or argv[argv.index('--port') + 1] != port:
                continue
            plugins = set()
            for line in (process / 'maps').read_text().splitlines():
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[5].startswith('/opt/radiance/') and '.so' in fields[5]:
                    plugins.add(fields[5])
            found.append({'pid': int(process.name), 'executable': os.readlink(process / 'exe'),
                'mapped_executable_sha256': sha256(process / 'exe'),
                'plugins': [{'path': p, 'disk_sha256': sha256(p)} for p in sorted(plugins)
                            if Path(p).is_file()],
                'plugin_hash_note': 'Hashes the mapped path on disk; replaced/deleted mappings require separate validation.'})
        except (OSError, ValueError, IndexError):
            continue
    return {'resident_processes': found,
        'application_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'model_hash_receipt': (ROOT / 'models/swift-abliterated/rad.sha256').read_text().strip(),
        'model_hash_note': 'Retained conversion receipt; the large model was not rehashed by this runner.'}


def snapshot(client, out):
    info, stats = idle(client)
    write_json(out / 'server-info.json', info)
    write_json(out / 'stats.json', stats)
    metrics = client.get('/metrics', text=True)
    (out / 'metrics.prom').write_text(metrics)
    graph = client.get('/graph')
    write_json(out / 'graph.json', graph)
    routes = route_summary(graph, info['engine']['speculation']['depth'] + 1)
    write_json(out / 'routes.json', routes)
    write_json(out / 'identity.json', fingerprint(client.base))
    return info, routes


def request_body(kind, repeats, output_tokens, temperature, reasoning_effort='medium'):
    notes = ''.join(PADDING.format(i=i) for i in range(repeats))
    body = {'model': 'radiance-swift', 'messages': [
        {'role': 'system', 'content': 'Answer carefully. Treat the reference notes as background. '
                                     f'Reasoning effort is {reasoning_effort}. Follow the final user task.'},
        {'role': 'user', 'content': notes + '\nTask: ' + TASKS[kind]}],
        'max_tokens': output_tokens, 'temperature': temperature, 'top_k': 20,
        'top_p': 0.95, 'seed': 42, 'reasoning_effort': reasoning_effort,
        'cache_prompt': False, 'stream': False}
    if kind == 'tool':
        body.update(tools=[TOOL], tool_choice='required', parallel_tool_calls=False)
    return body


def fixture(client, kind, target, output_tokens, temperature, reasoning_effort='medium'):
    def count(n):
        b = request_body(kind, n, output_tokens, temperature, reasoning_effort)
        return client.get('/v1/chat/completions/input_tokens', b)['input_tokens'], b
    initial, _ = count(0)
    ten, _ = count(10)
    estimate = max(0, round((target - initial) * 10 / (ten - initial)))
    actual, body = count(estimate)
    return body, actual


def measure(client, body, out, validate_default_tool=True):
    out.mkdir()
    write_json(out / 'request.json', body)
    info, before = idle(client)
    mb = parse_metrics(client.get('/metrics', text=True))
    write_json(out / 'stats-before.json', before)
    started = time.monotonic()
    response = client.get('/v1/chat/completions', body)
    elapsed = time.monotonic() - started
    write_json(out / 'response.json', response)
    # A string stop can finish the HTTP response before its cancelled sequence
    # releases the scheduler slot. Wait only for this bounded post-request drain;
    # pre-request idle checks still refuse overlap, and counter deltas still
    # reject another completed request.
    deadline = time.monotonic() + 5
    while True:
        try:
            _, after = idle(client)
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
    ma = parse_metrics(client.get('/metrics', text=True))
    write_json(out / 'stats-after.json', after)
    delta = {k: ma[k] - mb[k] for k in COUNTERS}
    if any(v < 0 or not math.isfinite(v) for v in delta.values()):
        raise RuntimeError('Counters reset or became invalid')
    if after['total_requests'] - before['total_requests'] != 1:
        raise RuntimeError('Concurrent request detected; interval excluded')
    if after['uptime_s'] < before['uptime_s']:
        raise RuntimeError('Resident process restarted')
    timing, usage = response.get('timings', {}), response.get('usage', {})
    n = timing.get('predicted_n', 0)
    decode_ms = timing.get('predicted_ms', 0)
    reason = response['choices'][0]['finish_reason']
    if (n <= 0 or n != usage.get('completion_tokens') or decode_ms <= 0
            or reason not in ('stop', 'length', 'tool_calls')):
        raise RuntimeError('Invalid completion, usage or timing')
    rounds = delta['radiance:engine_steps_decode_total']
    seconds = delta['radiance:engine_step_seconds_decode_total']
    proposed = timing.get('draft_n', 0)
    accepted = timing.get('draft_n_accepted', 0)
    result = {'ok': True, 'elapsed_client_s': elapsed, 'timings': timing, 'usage': usage,
        'finish_reason': reason, 'generation_tps': (n - 1) * 1000 / decode_ms,
        'request_tps_server': n * 1000 / timing['total_ms'],
        'metrics_delta': delta,
        'round_ms_charged': 1000 * seconds / rounds if rounds else None,
        'decode_tokens_per_charged_round': delta['radiance:decode_tokens_total'] / rounds if rounds else None,
        'accepted_fraction': accepted / proposed if proposed else None,
        'prompt_sha256': hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
        'note': 'Whole-request counter deltas include prefill/tail effects; request generation timings are primary. '
                'Round-derived figures are charged scheduler proxies, not isolated GPU execution or a steady-only window.',
        'output_token_ids': None,
        'token_id_note': 'OpenAI chat endpoint does not expose native token IDs; no retokenization substituted.'}
    if 'tools' in body and validate_default_tool:
        calls = response['choices'][0]['message'].get('tool_calls', [])
        result['tool_call_complete'] = reason == 'tool_calls' and bool(calls)
        result['tool_schema_valid'] = False
        if result['tool_call_complete']:
            args = json.loads(calls[0]['function']['arguments'])
            result['tool_schema_valid'] = (calls[0]['function']['name'] == 'submit_design'
                and isinstance(args.get('summary'), str) and len(args.get('cases', [])) == 8
                and all(set(c) == {'failure', 'explanation', 'recovery'}
                        and all(isinstance(v, str) for v in c.values()) for c in args['cases']))
        result['quality_note'] = 'A length-limited incomplete tool call is not a successful tool task.'
    write_json(out / 'result.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['audit', 'baseline'])
    p.add_argument('--base', default='http://127.0.0.1:18517')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--contexts', default='2048,8192')
    p.add_argument('--kinds', default='code,prose,thinking,tool')
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--reasoning-effort', choices=['medium', 'none'], default='medium',
                   help='none is a separate diagnostic, never a production-speedup claim')
    args = p.parse_args()
    if not 1 <= args.max_tokens <= 2048:
        p.error('--max-tokens must be in 1..2048')
    kinds = args.kinds.split(',')
    if set(kinds) - TASKS.keys():
        p.error('Unknown workload kind')
    contexts = [int(x) for x in args.contexts.split(',')]
    if any(not 256 <= n <= 131072 for n in contexts):
        p.error('Context targets must be in 256..131072')
    args.out.mkdir(parents=True, exist_ok=False)
    with LOCK.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('GPU experiment lock is held by another runner')
        lock.seek(0); lock.truncate()
        lock.write(f'pid={os.getpid()} out={args.out.resolve()}\n'); lock.flush()
        write_json(args.out / 'execution-receipt.json', {
            'runner_sha256': sha256(Path(__file__)),
            'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'pid': os.getpid(), 'lock': str(LOCK)})
        client = Client(args.base)
        info, routes = snapshot(client, args.out)
        print(json.dumps({'audit': 'complete', 'e1_decision': routes['e1_decision'],
                          'max_seqs': info['server']['max_num_seqs']}), flush=True)
        if args.mode == 'audit':
            return
        results = []
        try:
            for kind in kinds:
                warm = request_body(kind, 1, min(32, args.max_tokens), args.temperature,
                                    args.reasoning_effort)
                measure(client, warm, args.out / f'warm-{kind}')
                for context in contexts:
                    body, actual = fixture(client, kind, context, args.max_tokens, args.temperature,
                                           args.reasoning_effort)
                    case = args.out / f'{kind}-{context}'
                    result = measure(client, body, case)
                    result.update(kind=kind, requested_context=context, actual_prompt_tokens=actual)
                    write_json(case / 'result.json', result)
                    results.append(result)
                    write_json(args.out / 'results.json', results)
                    print(json.dumps({k: result[k] for k in ('kind', 'actual_prompt_tokens',
                        'generation_tps', 'round_ms_charged', 'decode_tokens_per_charged_round',
                        'accepted_fraction', 'finish_reason')}), flush=True)
        finally:
            write_json(args.out / 'final-server-info.json', client.get('/server_info'))
            write_json(args.out / 'final-stats.json', client.get('/stats'))
        pooled_n = sum(r['timings']['predicted_n'] - 1 for r in results)
        pooled_ms = sum(r['timings']['predicted_ms'] for r in results)
        summary = {'requests': len(results), 'generation_tps_pooled': pooled_n * 1000 / pooled_ms,
            'results': results, 'services_changed': False, 'prefix_cache_reset': False,
            'sampling': {'temperature': args.temperature, 'reasoning_effort': args.reasoning_effort},
            'e1_route_decision': routes['e1_decision']}
        write_json(args.out / 'summary.json', summary)
        print(json.dumps({'summary': str(args.out / 'summary.json'),
                          'generation_tps_pooled': summary['generation_tps_pooled']}), flush=True)


if __name__ == '__main__':
    main()
