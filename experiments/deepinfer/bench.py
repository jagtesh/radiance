#!/usr/bin/env python3
"""Sequential Radiance experiment runner; JSONL requests and service restoration.

Uses only Python's standard library. Run on the GPU host, not a device-less sandbox.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SERVICES = ('comfyui.service', 'radiance-swift.service')


def runtime_env():
    env = os.environ.copy()
    rocm_lib = '/opt/rocm/core-10.0/lib'
    env['LD_LIBRARY_PATH'] = rocm_lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + '\n')


def http(base, path, data=None, allow_empty=False):
    req = urllib.request.Request(base + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local'})
    with urllib.request.urlopen(req, timeout=600) as response:
        payload = response.read()
        return {} if allow_empty and not payload.strip() else json.loads(payload)


def state(name):
    r = subprocess.run(['systemctl', 'is-active', name], capture_output=True, text=True)
    return r.stdout.strip()


def gpu_telemetry():
    """Read-only board observations; missing sysfs metrics are left absent."""
    cards = []
    seen = set()
    for path in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
        try:
            resolved = str(path.resolve())
            if resolved in seen or (path / 'vendor').read_text().strip() != '0x1002':
                continue
            seen.add(resolved)
            item = {'device': resolved}
            for name in ('gpu_busy_percent', 'mem_info_vram_used', 'pp_dpm_sclk', 'pp_dpm_mclk'):
                try:
                    item[name] = (path / name).read_text().strip()
                except OSError:
                    pass
            for monitor in path.glob('hwmon/hwmon*'):
                for name in ('temp1_input', 'temp2_input', 'power1_average', 'power1_input'):
                    try:
                        item[name] = (monitor / name).read_text().strip()
                    except OSError:
                        pass
            cards.append(item)
        except OSError:
            pass
    return cards


def metadata():
    devices = []
    for p in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
        if not p.is_dir():
            continue
        item = {'path': str(p.resolve())}
        for key in ('vendor', 'device', 'mem_info_vram_total', 'mem_info_vram_used',
                    'gpu_busy_percent', 'current_link_speed', 'current_link_width'):
            try:
                item[key] = (p / key).read_text().strip()
            except OSError:
                pass
        devices.append(item)
    return {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'gpu_telemetry': gpu_telemetry(),
        'services': {s: state(s) for s in SERVICES}, 'devices': devices,
        'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff'], cwd=ROOT)).hexdigest(),
        'uname': list(os.uname()), 'cpu_count': os.cpu_count()}


def prompt(kind, target, nonce):
    if kind == 'code':
        unit = 'def rolling_mean(values, window):\n    return [sum(values[i:i+window])/window for i in range(len(values)-window+1)]\n\n'
        tail = '\nWrite a robust Python module with tests for streaming rolling statistics.\n```python\n'
    elif kind == 'json':
        unit = '{"sensor":"outdoor","temperature":21.5,"humidity":0.65,"valid":true}\n'
        tail = '\nGenerate a JSON array of similar sensor records with unique names and realistic values.\n['
    else:
        unit = 'A cache keeps frequently reused information near the processor. Capacity and memory bandwidth affect latency, while batching improves reuse across requests.\n'
        tail = '\nExplain the engineering tradeoffs in detail, using concrete examples and careful reasoning.\n'
    # Calibrated against the server tokenizer by workload(), not a character/token assumption.
    return f'Benchmark document {nonce}.\n' + unit * max(1, target) + tail


def workload(base, kind, token_target, nonce):
    probe = prompt(kind, 1, nonce)
    count = len(http(base, '/tokenize', {'content': probe})['tokens'])
    more = len(http(base, '/tokenize', {'content': prompt(kind, 11, nonce)})['tokens'])
    repeats = max(1, round((token_target - count) / max(1, (more - count) / 10)) + 1)
    return prompt(kind, repeats, nonce)


def chat_prompt(base, task, nonce):
    messages = [{'role': 'system', 'content': 'Request reference ' + nonce + '.\n' +
        'Answer the user accurately. Follow the requested output format.'},
        {'role': 'user', 'content': task}]
    return http(base, '/apply-template', {'messages': messages,
        'chat_template_kwargs': {'enable_thinking': False}})['prompt']


def validate_completion_final(final, tokens, body):
    if final is None:
        raise RuntimeError('stream ended without final timing record')
    if final.get('stop_type') not in ('eos', 'limit', 'word'):
        raise RuntimeError('invalid completion stop_type: ' + repr(final.get('stop_type')))
    timing = final.get('timings')
    if body.get('n_predict', 0) > 0:
        if not tokens:
            raise RuntimeError('positive-token request completed without output token IDs')
        required = ('prompt_n', 'prompt_ms', 'predicted_n', 'predicted_ms')
        if not isinstance(timing, dict) or any(k not in timing for k in required):
            raise RuntimeError('completion is missing required final timings')
        for key in required:
            value = timing[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise RuntimeError('invalid final timing ' + key + ': ' + repr(value))
        if timing['predicted_n'] <= 0:
            raise RuntimeError('positive-token request has zero predicted_n')
    return timing if isinstance(timing, dict) else {}


def request(base, body, tag, idx):
    req = urllib.request.Request(base + '/completion', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local'})
    start = time.monotonic()
    first = None
    events, tokens, chunks, probabilities = [], [], [], []
    final = None
    stream_error = None
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            for raw in response:
                if not raw.startswith(b'data: '):
                    continue
                data = raw[6:].strip()
                if data == b'[DONE]':
                    continue
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise RuntimeError('SSE completion event is not an object')
                if 'error' in event:
                    stream_error = event['error']
                    raise RuntimeError('SSE error: ' + json.dumps(stream_error, ensure_ascii=False))
                reasons = [event.get('finish_reason'), event.get('stop_type')]
                reasons.extend(c.get('finish_reason') for c in event.get('choices', []) if isinstance(c, dict))
                if any(r in ('error', 'cancelled', 'canceled') for r in reasons):
                    raise RuntimeError('SSE completion reports failure: ' + repr(reasons))
                now = time.monotonic()
                probabilities.extend(event.get('completion_probabilities', []))
                if event.get('stop'):
                    final = event
                elif event.get('tokens') or event.get('content'):
                    if first is None:
                        first = now
                    events.append({'at_ms': (now - start) * 1000,
                                   'token_count': len(event.get('tokens', []))})
                    tokens.extend(event.get('tokens', []))
                    chunks.append(event.get('content', ''))
        timing = validate_completion_final(final, tokens, body)
        elapsed = time.monotonic() - start
        return {'case': tag, 'index': idx, 'ok': True, 'elapsed_s': elapsed,
            'client_started_monotonic_ns': int(start * 1_000_000_000),
            'client_first_token_monotonic_ns': int(first * 1_000_000_000) if first is not None else None,
            'client_finished_monotonic_ns': time.monotonic_ns(),
            'ttft_ms': (first - start) * 1000 if first is not None else None,
            'timings': timing, 'tokens': tokens, 'events': events,
            'output_sha256': hashlib.sha256(''.join(chunks).encode()).hexdigest(),
            'output_text': ''.join(chunks),
            'prompt_sha256': hashlib.sha256(str(body['prompt']).encode()).hexdigest(),
            'temperature': body['temperature'], 'requested_output_tokens': body['n_predict'],
            'stop_type': final.get('stop_type'), 'completion_probabilities': probabilities}
    except Exception as exc:
        return {'case': tag, 'index': idx, 'ok': False,
                'elapsed_s': time.monotonic() - start, 'error': str(exc),
                'sse_error': stream_error, 'tokens': tokens, 'events': events,
                'partial_output_text': ''.join(chunks),
                'timings': final.get('timings', {}) if isinstance(final, dict) else {},
                'stop_type': final.get('stop_type') if isinstance(final, dict) else None,
                'prompt_sha256': hashlib.sha256(str(body.get('prompt', '')).encode()).hexdigest(),
                'requested_output_tokens': body.get('n_predict')}


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[max(0, math.ceil(len(values) * p) - 1)]


def validate_benchmark_schema(value, schema):
    """Validate exactly the object/type subset used by these benchmark manifests."""
    if set(schema) - {'type', 'properties', 'required', 'additionalProperties'}:
        raise ValueError('unsupported benchmark schema keyword')
    expected = schema.get('type')
    if expected == 'object':
        if not isinstance(value, dict):
            return False
        properties = schema.get('properties', {})
        return (all(key in value for key in schema.get('required', [])) and
                (schema.get('additionalProperties', True) or set(value) <= set(properties)) and
                all(validate_benchmark_schema(v, properties[k]) for k, v in value.items()
                    if k in properties))
    if expected == 'string':
        return isinstance(value, str)
    if expected == 'number':
        return type(value) in (int, float) and math.isfinite(value)
    raise ValueError('unsupported benchmark schema type')


def reject_json_constant(value):
    raise ValueError('non-JSON numeric constant: ' + value)


def measure(base, case, out):
    out.mkdir(parents=True, exist_ok=True)
    before = http(base, '/stats')
    rows = []
    kinds = case.get('kinds', ['code', 'prose', 'json'])
    n = case.get('requests', 6)
    concurrency = case.get('concurrency', 1)
    output = case.get('output_tokens', 128)
    chat_tasks = case.get('chat_tasks')
    prompts = ({kind: chat_prompt(base, chat_tasks[kind], 'warm-' + kind) for kind in kinds}
               if chat_tasks else
               {kind: workload(base, kind, case.get('prompt_tokens_by_kind', {}).get(kind, case.get('prompt_tokens', 2048)), 'fixed-' + kind)
                for kind in kinds})
    prepared_chat = ({i: chat_prompt(base, chat_tasks[kinds[i % len(kinds)]], f'{i:04d}')
                      for i in range(n)} if chat_tasks else {})
    common = {'n_predict': output, 'temperature': case.get('temperature', 0),
        'seed': 42, 'ignore_eos': True, 'stream': True,
        'top_k': 20, 'top_p': 0.95, 'cache_prompt': True}
    common.update(case.get('request_options', {}))
    for k in kinds:
        warm = request(base, dict(common, prompt=prompts[k], n_predict=16), case['id'] + '-warmup', -1)
        if not warm['ok']:
            raise RuntimeError('warmup failed: ' + warm['error'])
    http(base, '/reset_prefix_cache', {})
    before = http(base, '/stats')
    save(out / 'stats-before.json', before)
    save(out / 'case.json', case)
    samples = []
    sampling_done = threading.Event()
    def sample_stats():
        while not sampling_done.is_set():
            try:
                stat = http(base, '/stats')
                samples.append({'at': time.monotonic(), 'running': stat.get('running'),
                    'waiting': stat.get('waiting'), 'cards': stat.get('cards'),
                    'kv_util': stat.get('kv_util'), 'gpu_telemetry': gpu_telemetry()})
            except Exception:
                pass
            sampling_done.wait(0.5)
    monitor = threading.Thread(target=sample_stats, daemon=True)
    monitor.start()
    start = time.monotonic()
    lock = threading.Lock()
    def one(i):
        k = kinds[i % len(kinds)]
        text = prompts[k]
        if chat_tasks:
            text = prepared_chat[i]
        elif not case.get('reuse_prefix', False):
            text = f'Unique request {i:04d}.\n' + text
        if case.get('append_text_per_request'):
            text += case['append_text_per_request'] * i
        row = request(base, dict(common, prompt=text), case['id'], i)
        row['kind'] = k
        if row['ok'] and 'json_schema' in common:
            try:
                value = json.loads(row['output_text'], parse_constant=reject_json_constant)
                row['json_valid'] = True
            except ValueError:
                row['json_valid'] = False
                row['schema_valid'] = False
            else:
                try:
                    row['schema_valid'] = validate_benchmark_schema(value, common['json_schema'])
                except ValueError as exc:
                    row['schema_valid'] = None
                    row['schema_validation_error'] = str(exc)
        with lock:
            with (out / 'requests.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(one, range(n)))
    wall = time.monotonic() - start
    sampling_done.set()
    monitor.join(timeout=2)
    save(out / 'samples.json', samples)
    after = http(base, '/stats')
    save(out / 'stats-after.json', after)
    good = [r for r in rows if r['ok']]
    delta = {k: after[k] - before[k] for k in (
        'steps', 'steps_prefill', 'steps_decode', 'step_ns', 'step_ns_decode',
        'checkpoints_written', 'prefill_chunks_capped', 'preemptions')
        if k in before and k in after}
    count = sum(r['timings'].get('predicted_n', len(r['tokens'])) for r in good)
    summary = {'id': case['id'], 'ok': len(good) == n, 'requests': n,
        'successful_requests': len(good), 'wall_s': wall, 'output_tokens': count,
        'aggregate_output_tps': count / wall, 'concurrency': concurrency,
        'ttft_median_ms': statistics.median([r['ttft_ms'] for r in good if r['ttft_ms'] is not None]) if any(r['ttft_ms'] is not None for r in good) else None,
        'ttft_p95_ms': percentile([r['ttft_ms'] for r in good], .95),
        'request_median_s': statistics.median([r['elapsed_s'] for r in good]) if good else None,
        'request_p95_s': percentile([r['elapsed_s'] for r in good], .95),
        'decode_tps_median': statistics.median([r['timings'].get('predicted_per_second', 0) for r in good]) if good else None,
        'prompt_tokens': sum(r['timings'].get('prompt_n', 0) for r in good),
        'cached_tokens': sum(r['timings'].get('cache_n', 0) for r in good),
        'draft_tokens': sum(r['timings'].get('draft_n', 0) for r in good),
        'accepted_draft_tokens': sum(r['timings'].get('draft_n_accepted', 0) for r in good),
        'sampled_peak_card_vram_bytes': max((card['vram_used'] for sample in samples for card in (sample.get('cards') or [])), default=None),
        'stats_delta': delta,
        'measurement_notes': 'p95 is empirical nearest rank; small request counts are exploratory. Stream events may contain multiple speculative tokens; events are burst timings, not individual token latency.'}
    save(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def stop_process(proc):
    if proc is not None and proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def suite(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot = metadata()
    save(out / 'host-before.json', snapshot)
    if snapshot['services']['comfyui.service'] == 'active':
        queue = http('http://127.0.0.1:8188', '/queue')
        save(out / 'comfy-queue-before.json', queue)
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError('ComfyUI has pending work; refusing to interrupt it')
    if http('http://127.0.0.1:8000', '/health').get('in_flight', 0):
        raise RuntimeError('Radiance has active requests; retry when idle')
    cases = json.loads(Path(args.matrix).read_text())
    proc = None
    summaries = []
    try:
        subprocess.run(['systemctl', 'stop', 'comfyui.service', 'radiance-swift.service'], check=True)
        time.sleep(5)
        if args.components:
            plugin = Path(args.home).resolve() / 'kernels/libr4d.so'
            for repeat in range(3):
                command = [str(Path(args.components).resolve()), str(plugin), '248320', '17408', '200']
                component = subprocess.run(command, env=runtime_env(), text=True, capture_output=True, timeout=120)
                (out / f'kernel-components-{repeat}.jsonl').write_text(component.stdout)
                (out / f'kernel-components-{repeat}.stderr').write_text(component.stderr)
                save(out / f'kernel-components-{repeat}.json', {'argv': command,
                    'returncode': component.returncode,
                    'rows': [json.loads(line) for line in component.stdout.splitlines() if line.startswith('{')],
                    'stderr': component.stderr})
                print(json.dumps({'component_repeat': repeat, 'returncode': component.returncode}), flush=True)
        if args.native_components:
            plugin = Path(args.home).resolve() / 'kernels/libr4d.so'
            for repeat in range(3):
                command = [str(Path(args.native_components).resolve()), str(plugin), '20', str(repeat)]
                component = subprocess.run(command, env=runtime_env(), text=True,
                                           capture_output=True, timeout=120)
                (out / f'native-sampler-{repeat}.jsonl').write_text(component.stdout)
                save(out / f'native-sampler-{repeat}.json', {'argv': command,
                    'returncode': component.returncode,
                    'rows': [json.loads(line) for line in component.stdout.splitlines() if line.startswith('{')],
                    'stderr': component.stderr,
                    'binary_sha256': hashlib.sha256(Path(command[0]).read_bytes()).hexdigest(),
                    'plugin_sha256': hashlib.sha256(plugin.read_bytes()).hexdigest(),
                    'scope': 'Native AQL tape replay of complete sampling chains. M counts logits rows, not simultaneous hosted sessions.'})
                print(json.dumps({'native_sampler_repeat': repeat,
                                  'returncode': component.returncode}), flush=True)
                if component.returncode:
                    raise RuntimeError('Native sampler correctness/measurement failed; inspect saved result')
        for case in cases:
            case_out = out / case.get('result_group', '') / case['id']
            if (case_out / 'summary.json').exists():
                continue
            case_out.mkdir(parents=True, exist_ok=True)
            env = runtime_env()
            # Exp toggles never leak from one case into another.
            env = {k: v for k, v in env.items() if not k.startswith('RADIANCE_EXP_')}
            env.update(case.get('env', {}))
            binary = ROOT / 'experiments/deepinfer/artifacts/original/radiance' if case.get('binary') == 'original' else Path(args.binary).resolve()
            home = ROOT / 'experiments/deepinfer/artifacts/original/radiance_home' if case.get('binary') == 'original' else Path(args.home).resolve()
            binary = Path(case.get('binary_path', binary)).resolve()
            home = Path(case.get('home_path', home)).resolve()
            env['RADIANCE_HOME'] = str(home)
            cmd = [str(binary), '--model', str(ROOT / 'models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad'),
                '--tp', '1', '--max-model-len', str(case.get('max_context', 114656)),
                '--kv-cache-dtype', 'fp8', '--max-num-seqs', str(case.get('max_seqs', 1)),
                '--max-num-batched-tokens', str(case.get('batch_tokens', 2048)),
                '--gpu-headroom-mib', str(case.get('headroom_mib', 1024)),
                '--served-model-name', 'radiance-experiment', '--api-key', 'local',
                '--host', '127.0.0.1', '--port', str(args.port)] + case.get('flags', [])
            server_cmd = list(cmd)
            prefix = case.get('prefix_command', [])
            if not isinstance(prefix, list) or any(not isinstance(part, str) or not part for part in prefix):
                raise ValueError('prefix_command must be a JSON array of nonempty argv strings')
            prefix = [part.replace('{case_out}', str(case_out.resolve())) for part in prefix]
            cmd = prefix + server_cmd  # argv only, never a shell command
            save(case_out / 'invocation.json', {'argv': cmd, 'server_argv': server_cmd,
                'prefix_command': prefix, 'experiment_env': case.get('env', {}),
                'radiance_home': env['RADIANCE_HOME'], 'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
                'comfy_state': state('comfyui.service')})
            try:
                with (case_out / 'server.log').open('w') as log:
                    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                    base = f'http://127.0.0.1:{args.port}'
                    ready = False
                    for _ in range(180):
                        if proc.poll() is not None:
                            raise RuntimeError(f'server exited during startup ({proc.returncode})')
                        try:
                            http(base, '/health')
                            ready = True
                            break
                        except Exception:
                            time.sleep(1)
                    if not ready:
                        raise RuntimeError('server startup timed out')
                    summaries.append(measure(base, case, case_out))
            except Exception as exc:
                save(case_out / 'failure.json', {'error': str(exc)})
                print(json.dumps({'id': case['id'], 'ok': False, 'error': str(exc)}), flush=True)
            finally:
                stop_process(proc)
                proc = None
                time.sleep(2)
    finally:
        stop_process(proc)
        # Restore exactly the previously active services, including simultaneous operation.
        for name in reversed(SERVICES):
            if snapshot['services'][name] == 'active':
                subprocess.run(['systemctl', 'start', name], check=False)
        if snapshot['services']['radiance-swift.service'] == 'active':
            for _ in range(120):
                try:
                    http('http://127.0.0.1:8000', '/health')
                    break
                except Exception:
                    time.sleep(1)
        save(out / 'host-after.json', metadata())
        save(out / 'suite-summary.json', summaries)


def main():
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    live = sub.add_parser('live')
    live.add_argument('--url', default='http://127.0.0.1:8000')
    live.add_argument('--out', required=True)
    live.add_argument('--label', default='shared-original-baseline')
    live.add_argument('--requests', type=int, default=6)
    seq = sub.add_parser('suite')
    seq.add_argument('--out', required=True)
    seq.add_argument('--matrix', required=True)
    seq.add_argument('--binary', default=str(ROOT / 'build/bin/radiance'))
    seq.add_argument('--home', default=str(ROOT / 'build/radiance_home'))
    seq.add_argument('--port', type=int, default=18080)
    seq.add_argument('--components', help='Optional compiled component executable; run sequentially before server cases')
    seq.add_argument('--native-components', help='Optional native AQL sampler fixture; run sequentially before server cases')
    args = p.parse_args()
    if args.mode == 'suite':
        suite(args)
    else:
        save(Path(args.out) / 'host.json', metadata())
        measure(args.url, {'id': args.label, 'requests': args.requests}, Path(args.out))


if __name__ == '__main__':
    main()
