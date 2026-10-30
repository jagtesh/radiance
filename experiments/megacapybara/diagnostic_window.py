#!/usr/bin/env python3
"""Explicitly authorized, serial diagnostic window with service restoration.

Stops llama-swap (losing resident caches), runs only synthetic fixtures, then
restores its unchanged deployment. Never overwrites a production artifact.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from run import Client, LOCK, ROOT, fixture, idle, measure, request_body, sha256, snapshot, write_json
from first_rejection_report import report

BUILD = ROOT / 'build/megacapybara-draft-diag'
PINNED = {
    'bin/radiance': 'c29ea2f815c5bb04610d9ec68e098a93fa621ded953d1ac68fc3b6f996c2095a',
    'radiance_home/architectures/qwen35_fp8.so': 'b5b0a3e7b75021fb71150ea6b8a1a9e8c93a19dd6ff209e3263ce97e131130ec',
    'radiance_home/kernels/libr4d.so': '8ba66488ecf3b0ffaddcfa7dac55c72daed4942d0dfd225323a27e0bf75362e1',
    'radiance_home/kernels/libavx.so': 'd828efe241494107bb57cebc46525308fe197476b2dccdc128a605392fa54d64',
    'radiance_home/kernels/libref.so': '1c7d1ee9350df4d0ac2e2f75e31893e5859fdf31ba546e5b499ce9b08327e14b',
    'radiance_home/kernels/spechub.so': '8ceb51a955883dcc2c25a6fbd21f4d52082298d3fa908ab84c4bf2d46a4c0d6f',
    'radiance_home/quantizers/libquant.so': '6195445f5dc50e0045bf21bdd1dc0e950fbd3fb470b27c38d5ef8c8293427fe5',
}


def declaration_signature(graph):
    """Compare resolved graph configuration, not cold/warm 'issued' history."""
    return {'model': graph['model'], 'counts': graph['counts'], 'ops': [
        {'index': op['index'], 'op': op['op'], 'geometry': op['geometry'],
         'range_lo': op.get('range_lo'), 'range_hi': op.get('range_hi'),
         'weights': op.get('weights', []),
         'bands': [{'hi': b['hi'],
                    'device': (b.get('device') or {}).get('kernel'),
                    'host': (b.get('host') or {}).get('kernel')}
                   for b in op.get('bands', [])]}
        for op in graph['ops']]}


def service(action, out):
    result = subprocess.run(['systemctl', action, 'llama-swap.service'],
                            capture_output=True, text=True, timeout=90)
    write_json(out / f'service-{action}.json', {'returncode': result.returncode,
               'stdout': result.stdout, 'stderr': result.stderr})
    result.check_returncode()


def ready(client, child=None):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            raise RuntimeError(f'Diagnostic exited during startup: {child.returncode}')
        try:
            return idle(client)
        except (OSError, ValueError, RuntimeError):
            time.sleep(0.5)
    raise TimeoutError('Server did not become ready within 240 seconds')


def router_load():
    # Existing loopback deployment credential; do not retain headers in receipts.
    req = urllib.request.Request('http://127.0.0.1:8000/upstream/radiance-swift/health',
                                  headers={'Authorization': 'Bearer local'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 30
    while True:
        try:
            with opener.open('http://127.0.0.1:8000/health', timeout=5) as response:
                if response.status == 200:
                    break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)
    with opener.open(req, timeout=180) as response:
        return {'status': response.status, 'body': response.read().decode()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--allow-service-stop', action='store_true', required=True)
    p.add_argument('--mode', choices=('diagnostic', 'learned', 'unary', 'edge'), default='diagnostic')
    p.add_argument('--edge-scale', type=float)
    p.add_argument('--screen', action='store_true',
                   help='Run only the four long fixtures at 384 tokens; still restore and verify production')
    p.add_argument('--port', type=int, default=18518)
    args = p.parse_args()
    if not 1024 <= args.port <= 65535 or args.port in (8000, 18517):
        p.error('Diagnostic port must be unprivileged and distinct from production')
    if args.mode == 'edge':
        if args.edge_scale is None or not 0.0 <= args.edge_scale <= 4.0:
            p.error('--mode edge requires --edge-scale in [0,4]')
    elif args.edge_scale is not None:
        p.error('--edge-scale is valid only with --mode edge')
    if args.screen and args.mode == 'diagnostic':
        p.error('--screen is for uninstrumented serving variants')
    os.umask(0o077)
    client = Client(f'http://127.0.0.1:{args.port}')
    live = Client('http://127.0.0.1:18517')
    with LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['systemctl', 'is-active', 'llama-swap.service'], text=True).strip() != 'active':
            raise RuntimeError('Expected llama-swap to be active before the window')
        before_info, before_stats = idle(live)
        with socket.socket() as port:
            # Like the server, permit reusing TIME_WAIT connections after a
            # previous window; an active listener still prevents this bind.
            port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            port.bind(('127.0.0.1', args.port))
        for name, expected in PINNED.items():
            if sha256(BUILD / name) != expected:
                raise RuntimeError(f'Reviewed artifact changed: {name}')
        args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(args.out / 'live-before-info.json', before_info)
        write_json(args.out / 'live-before-stats.json', before_stats)
        (args.out / 'live-before').mkdir()
        snapshot(live, args.out / 'live-before')
        receipt = {'authorized_service_stop': True, 'original_cached_tokens': before_stats['kv_tokens_cached'],
                   'diagnostic_build': str(BUILD), 'artifact_sha256': PINNED,
                   'runner_sha256': sha256(__file__), 'restored': False,
                   'mode': args.mode,
                   'edge_scale': args.edge_scale,
                   'screen': args.screen,
                   'timing_limit': ('Readback and disabled issue-ahead: not serving speed evidence.'
                                    if args.mode == 'diagnostic' else 'Uninstrumented bounded serving trial, not a sustained claim.')}
        profile = json.loads((ROOT / 'deploy/llama-swap/profiles/radiance-swift-with-critic.json').read_text())
        command = [s.replace('{root}', str(ROOT)).replace('{port}', str(args.port)) for s in profile['command']]
        command[0] = str(BUILD / 'bin/radiance')
        # Current AVX schema omits logit_softcap.mult; exclude it rather than
        # changing unrelated serving code. Swift's issued path must stay on GPU.
        command += ['--kernels', 'libr4d,spechub,libref']
        receipt['command'] = command
        env = dict(os.environ, RADIANCE_HOME=f'{BUILD}/radiance_home', LD_LIBRARY_PATH='/opt/rocm/core-10.0/lib')
        env.pop('RADIANCE_DEBUG_DFLASH_FIRST_REJECTION', None)
        env.pop('RADIANCE_EXP_DFLASH_UNARY_ONLY', None)
        env.pop('RADIANCE_EXP_DFLASH_EDGE_SCALE', None)
        env.pop('RADIANCE_EXP_DFLASH_SELECTOR_TOPK', None)
        if args.mode == 'diagnostic':
            env['RADIANCE_DEBUG_DFLASH_FIRST_REJECTION'] = '1'
        else:
            env['RADIANCE_EXP_DFLASH_UNARY_ONLY'] = '1' if args.mode == 'unary' else '0'
            if args.mode == 'edge':
                env['RADIANCE_EXP_DFLASH_EDGE_SCALE'] = format(args.edge_scale, '.9g')
        child = None
        stop_attempted = False
        started = time.monotonic()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            stop_attempted = True
            print('Stopping llama-swap for authorized diagnostic window', flush=True)
            service('stop', args.out)
            if subprocess.run(['systemctl', 'is-active', '--quiet', 'llama-swap.service']).returncode == 0:
                raise RuntimeError('Router is unexpectedly still active')
            with (args.out / 'server.stdout').open('wb') as stdout, (args.out / 'server.stderr').open('wb') as stderr:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                receipt['candidate_pid'] = child.pid
                ready(client, child)
                (args.out / 'audit').mkdir()
                info, routes = snapshot(client, args.out / 'audit')
                if routes['declared_model']['max_seqs'] != 2 or info['engine']['speculation']['depth'] != 7:
                    raise RuntimeError('Candidate changed slot/depth configuration')
                identity = json.loads((args.out / 'audit/identity.json').read_text())
                process = next(r for r in identity['resident_processes'] if r['pid'] == child.pid)
                mapped = {r['path']: r['disk_sha256'] for r in process['plugins']}
                for name, digest in PINNED.items():
                    if name == 'radiance_home/kernels/libavx.so':
                        continue  # Deliberately excluded schema-incompatible fallback.
                    if name.startswith('radiance_home/kernels/') or name.startswith('radiance_home/architectures/'):
                        if mapped.get(str(BUILD / name)) == digest:
                            continue
                        raise RuntimeError(f'Candidate plugin not mapped: {name}')
                if process['mapped_executable_sha256'] != PINNED['bin/radiance']:
                    raise RuntimeError('Candidate executable mismatch')
                graph = json.loads((args.out / 'audit/graph.json').read_text())
                if args.mode == 'diagnostic' and not any((b.get('device') or {}).get('kernel') == 'cast_i32_i32'
                           for op in graph['ops'] for b in op.get('bands', [])):
                    raise RuntimeError('Snapshot copy not selected in graph')
                selectors = [op for op in graph['ops'] if op['op'] == 'dflash_select']
                width = 1 if args.mode == 'unary' else 16
                if len(selectors) != 2 or any(f'top_k={width} ' not in op['geometry'] for op in selectors):
                    raise RuntimeError('Selector declaration does not match requested variant')
                print(f'Candidate ready; two slots, seven drafts, mode={args.mode}, selector K={width}'
                      + (f', edge scale={args.edge_scale:g}' if args.mode == 'edge' else ''), flush=True)

                def run_case(name, body, validate_default_tool=True):
                    begin = (args.out / 'server.stderr').stat().st_size
                    result = measure(client, body, args.out / name, validate_default_tool)
                    if args.mode != 'diagnostic':
                        print(json.dumps({'case': name, 'generation_tps': result['generation_tps'],
                              'round_ms': result['round_ms_charged'],
                              'yield': result['decode_tokens_per_charged_round'],
                              'acceptance': result['accepted_fraction'], 'finish': result['finish_reason']}), flush=True)
                        return result
                    end = (args.out / 'server.stderr').stat().st_size
                    with (args.out / 'server.stderr').open('rb') as source:
                        source.seek(begin)
                        log = source.read(end - begin).decode()
                    (args.out / name / 'diagnostic.stderr').write_text(log)
                    parsed = report(log.splitlines())
                    write_json(args.out / name / 'first-rejections.json', parsed)
                    print(json.dumps({'case': name, 'coverage': parsed['capture_coverage'],
                                      'categories': parsed['categories'], 'finish': result['finish_reason']}), flush=True)
                    if not parsed['valid'] or parsed['capture_coverage']['unmatched']:
                        raise RuntimeError(f'Invalid or unmatched first-rejection capture in {name}')
                    if name.endswith(('-sampled', '-greedy')) and not parsed['capture_coverage']['matched']:
                        raise RuntimeError(f'No diagnostic records on long fixture: {name}')
                    return result

                for kind in ('code', 'thinking'):
                    run_case(f'warm-{kind}', request_body(kind, 1, 32, 1.0))
                    long_tokens = 384 if args.screen else 1024
                    body, _ = fixture(client, kind, 2048, long_tokens, 1.0)
                    run_case(f'{kind}-sampled', body)
                    body, _ = fixture(client, kind, 2048, long_tokens, 0.0)
                    run_case(f'{kind}-greedy', body)
                if args.mode == 'edge':
                    marker = f'experimental DFlash2 edge scale {args.edge_scale:g} enabled'
                    receipt['edge_scale_log_marker'] = marker
                    if marker not in (args.out / 'server.stderr').read_text():
                        raise RuntimeError('Edge-scale kernel did not report the requested value')
                if not args.screen:
                    simple = {'model': 'radiance-swift', 'temperature': 0, 'max_tokens': 128,
                              'reasoning_effort': 'none', 'cache_prompt': False, 'stream': False}
                    natural = run_case('natural-stop', dict(simple, messages=[{'role': 'user', 'content': 'Reply with exactly OK and nothing else.'}]))
                    stopped = run_case('string-stop', dict(simple, stop=['7'], messages=[{'role': 'user', 'content': 'Count from 1 to 20, one number per line. No other text.'}]))
                    tools = [{'type': 'function', 'function': {'name': 'record_value', 'strict': True,
                              'parameters': {'type': 'object', 'properties': {'value': {'type': 'integer'}},
                                             'required': ['value'], 'additionalProperties': False}}}]
                    # Custom minimal tool schema: validate directly, not run.py's eight-case fixture validator.
                    tool_body = dict(simple, tools=tools, tool_choice='required', parallel_tool_calls=False,
                                     messages=[{'role': 'user', 'content': 'Call record_value with value 42.'}])
                    run_case('minimal-tool', tool_body, validate_default_tool=False)
                    tool_response = json.loads((args.out / 'minimal-tool/response.json').read_text())
                    tool_choice = tool_response['choices'][0]
                    calls = tool_choice['message'].get('tool_calls', [])
                    tool_valid = (tool_choice['finish_reason'] == 'tool_calls' and len(calls) == 1
                                  and calls[0]['function']['name'] == 'record_value'
                                  and json.loads(calls[0]['function']['arguments']) == {'value': 42})
                    continuation = run_case('continuation', dict(simple, messages=[{'role': 'user', 'content': 'What is 6 times 7? Reply with the number only.'},
                             {'role': 'assistant', 'content': '42'}, {'role': 'user', 'content': 'And 7 times 8? Reply with the number only.'}]))
                    checks = {'natural_finish_stop': natural['finish_reason'] == 'stop',
                              'string_finish_stop': stopped['finish_reason'] == 'stop',
                              'minimal_tool_valid': tool_valid,
                              'continuation_finish_stop': continuation['finish_reason'] == 'stop'}
                    write_json(args.out / 'behavior-checks.json', checks)
                    receipt['behavior_checks'] = checks
                idle(client)
                if args.mode == 'diagnostic':
                    all_logs = (args.out / 'server.stderr').read_text()
                    combined = report(all_logs.splitlines())
                    write_json(args.out / 'first-rejections-all.json', combined)
                    receipt['capture_valid'] = (combined['valid'] and not combined['capture_coverage']['unmatched']
                                                and combined['capture_coverage']['matched'] > 0)
                (args.out / 'final-audit').mkdir()
                _, final_routes = snapshot(client, args.out / 'final-audit')
                if args.mode == 'diagnostic' and not final_routes['selected_kernel_counts_at_verify_rows'].get('cast_i32_i32', 0):
                    raise RuntimeError('Snapshot kernel was declared but not issued')
                write_json(args.out / 'final-candidate-stats.json', client.get('/stats'))
        except BaseException as exc:
            receipt['error'] = repr(exc)
            raise
        finally:
            # Recovery must survive a second interrupt and a child-cleanup exception.
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            try:
                if child is not None and child.poll() is None:
                    try:
                        child.terminate()
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        try:
                            child.kill()
                        except ProcessLookupError:
                            pass
                        child.wait(timeout=10)
            except BaseException as exc:
                receipt['cleanup_error'] = repr(exc)
            try:
                if stop_attempted:
                    print('Restoring llama-swap and the unchanged production Swift model', flush=True)
                    service('start', args.out)
                    if child is not None and child.poll() is None:
                        raise RuntimeError('Router restarted, but candidate still alive; model reload refused')
                    write_json(args.out / 'router-load.json', router_load())
                    ready(live)
                    (args.out / 'live-restored').mkdir()
                    snapshot(live, args.out / 'live-restored')
                    original = json.loads((args.out / 'live-before/identity.json').read_text())['resident_processes']
                    restored = json.loads((args.out / 'live-restored/identity.json').read_text())['resident_processes']
                    def signature(processes):
                        if len(processes) != 1:
                            raise RuntimeError('Expected exactly one matching resident process')
                        proc = processes[0]
                        return proc['mapped_executable_sha256'], proc['plugins']
                    if signature(original) != signature(restored):
                        raise RuntimeError('Restored executable/plugin identities changed')
                    original_graph = json.loads((args.out / 'live-before/graph.json').read_text())
                    restored_graph = json.loads((args.out / 'live-restored/graph.json').read_text())
                    if declaration_signature(original_graph) != declaration_signature(restored_graph):
                        raise RuntimeError('Restored graph route/config differs from original')
                    health_body = {'model': 'radiance-swift', 'messages': [{'role': 'user', 'content': 'Reply with exactly READY.'}],
                                   'temperature': 0, 'max_tokens': 32, 'reasoning_effort': 'none', 'cache_prompt': False}
                    measure(live, health_body, args.out / 'restored-inference')
                    receipt['restored'] = True
                    print('Production model restored; inference check passed', flush=True)
            except BaseException as exc:
                receipt['restore_error'] = repr(exc)
                raise
            finally:
                receipt['elapsed_s'] = time.monotonic() - started
                write_json(args.out / 'window-receipt.json', receipt)


if __name__ == '__main__':
    main()
