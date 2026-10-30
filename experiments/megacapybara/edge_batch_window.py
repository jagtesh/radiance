#!/usr/bin/env python3
"""One authorized service outage for serial DFlash2 edge-scale candidates.

The GPU lock is held across the whole batch. Candidate processes never overlap, and
llama-swap is restored once in the finalizer after every candidate has exited.
"""
import fcntl
import argparse
import json
import os
import re
import sys
from pathlib import Path
import signal
import subprocess
import time

from diagnostic_window import (BUILD, PINNED, declaration_signature, ready, router_load,
                               service)
from run import (Client, LOCK, ROOT, fixture, idle, measure, request_body, sha256, snapshot,
                 write_json)


SUITES = {
    'initial': {
        'out': '20261030-e4-edge-batch',
        'kinds': ('code', 'thinking'),
        'variants': (
            {'name': 'screen-1p5', 'scale': 1.5, 'max_tokens': 384, 'behavior': False, 'port': 18535},
            {'name': 'full-1', 'scale': 1.0, 'max_tokens': 1024, 'behavior': False, 'port': 18536},
            {'name': 'full-0p5', 'scale': 0.5, 'max_tokens': 1024, 'behavior': True, 'port': 18537},
        ),
    },
    # Reverse treatment order relative to the calibration batch and use held-out task families.
    'heldout': {
        'out': '20261030-e4-edge-heldout',
        'kinds': ('prose', 'tool'),
        'variants': (
            {'name': 'full-0p5', 'scale': 0.5, 'max_tokens': 1024, 'behavior': False, 'port': 18538},
            {'name': 'full-1', 'scale': 1.0, 'max_tokens': 1024, 'behavior': False, 'port': 18539},
        ),
    },
    'position': {
        'out': '20261030-e4-edge-position',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'variants': (
            {'name': 'tail-0p5', 'scale': '1,0.5', 'max_tokens': 384, 'behavior': False, 'port': 18540},
            {'name': 'head-0p5', 'scale': '0.5,1', 'max_tokens': 384, 'behavior': False, 'port': 18541},
            {'name': 'control-1', 'scale': '1', 'max_tokens': 384, 'behavior': False, 'port': 18542},
        ),
    },
    'head-tune': {
        'out': '20261030-e4-edge-head-tune',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'modes': (('sampled', 1.0),),
        'variants': (
            {'name': 'head-0p25', 'scale': '0.25,1', 'max_tokens': 384, 'behavior': False, 'port': 18543},
            {'name': 'head-0p75', 'scale': '0.75,1', 'max_tokens': 384, 'behavior': False, 'port': 18544},
            {'name': 'control-1', 'scale': '1', 'max_tokens': 384, 'behavior': False, 'port': 18545},
        ),
    },
    'head-full': {
        'out': '20261030-e4-edge-head-full',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'modes': (('sampled', 1.0),),
        'variants': (
            {'name': 'head-0p5', 'scale': '0.5,1', 'max_tokens': 1024, 'behavior': True, 'port': 18546},
            {'name': 'control-1', 'scale': '1', 'max_tokens': 1024, 'behavior': False, 'port': 18547},
        ),
    },
    'topk': {
        'out': '20261030-e4-selector-topk',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'variants': (
            {'name': 'topk-4', 'scale': '1', 'topk': 4, 'max_tokens': 384, 'behavior': False, 'port': 18548},
            {'name': 'topk-8', 'scale': '1', 'topk': 8, 'max_tokens': 384, 'behavior': False, 'port': 18549},
            {'name': 'topk-12', 'scale': '1', 'topk': 12, 'max_tokens': 384, 'behavior': False, 'port': 18550},
            {'name': 'topk-16', 'scale': '1', 'topk': 16, 'max_tokens': 384, 'behavior': False, 'port': 18551},
        ),
    },
    'topk-full': {
        'out': '20261030-e4-selector-topk-full',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'variants': (
            {'name': 'topk-8', 'scale': '1', 'topk': 8, 'max_tokens': 1024, 'behavior': True, 'port': 18552},
            {'name': 'topk-16', 'scale': '1', 'topk': 16, 'max_tokens': 1024, 'behavior': False, 'port': 18553},
        ),
    },
    'topk12-full': {
        'out': '20261030-e4-selector-topk12-full',
        'kinds': ('code', 'prose', 'thinking', 'tool'),
        'modes': (('sampled', 1.0),),
        'variants': (
            {'name': 'topk-12', 'scale': '1', 'topk': 12, 'max_tokens': 1024, 'behavior': True, 'port': 18554},
        ),
    },
}


def scale_text(variant):
    value = variant['scale']
    return value if isinstance(value, str) else format(value, '.9g')


def scale_marker(variant):
    text = scale_text(variant)
    if ',' in text:
        first, later = text.split(',', 1)
        return f'experimental DFlash2 edge scale first={float(first):g} later={float(later):g} enabled'
    return f'experimental DFlash2 edge scale {float(text):g} enabled'


def command(port):
    profile = json.loads((ROOT / 'deploy/llama-swap/profiles/radiance-swift-with-critic.json').read_text())
    result = [s.replace('{root}', str(ROOT)).replace('{port}', str(port)) for s in profile['command']]
    result[0] = str(BUILD / 'bin/radiance')
    return result + ['--kernels', 'libr4d,spechub,libref']


def validate_candidate(client, child, out, expected_topk=16, coupled=False):
    info, routes = snapshot(client, out / 'audit')
    if routes['declared_model']['max_seqs'] != 2 or info['engine']['speculation']['depth'] != 7:
        raise RuntimeError('Candidate changed slot/depth configuration')
    identity = json.loads((out / 'audit/identity.json').read_text())
    process = next(r for r in identity['resident_processes'] if r['pid'] == child.pid)
    mapped = {r['path']: r['disk_sha256'] for r in process['plugins']}
    for name, digest in PINNED.items():
        if name == 'radiance_home/kernels/libavx.so':
            continue
        if name.startswith('radiance_home/kernels/') or name.startswith('radiance_home/architectures/'):
            if mapped.get(str(BUILD / name)) != digest:
                raise RuntimeError(f'Candidate plugin not mapped: {name}')
    if process['mapped_executable_sha256'] != PINNED['bin/radiance']:
        raise RuntimeError('Candidate executable mismatch')
    graph = json.loads((out / 'audit/graph.json').read_text())
    selectors = [op for op in graph['ops'] if op['op'] ==
                 ('dflash_select_coupled' if coupled else 'dflash_select')]
    if len(selectors) != 2 or any(f'top_k={expected_topk} ' not in op['geometry'] for op in selectors):
        raise RuntimeError(f'Expected two selector K={expected_topk} declarations')
    if coupled:
        verifiers = [op for op in graph['ops'] if op['op'] == 'dflash_couple_verify']
        if len(verifiers) != 1 or not any(
                (b.get('device') or {}).get('kernel') == 'spechub_dflash_couple_verify'
                for b in verifiers[0].get('bands', [])):
            raise RuntimeError('Coupled DFlash2 device verifier missing')


def run_case(client, out, name, body, validate_default_tool=True):
    result = measure(client, body, out / name, validate_default_tool)
    print(json.dumps({'variant': out.name, 'case': name,
                      'generation_tps': result['generation_tps'],
                      'round_ms': result['round_ms_charged'],
                      'yield': result['decode_tokens_per_charged_round'],
                      'acceptance': result['accepted_fraction'],
                      'finish': result['finish_reason']}), flush=True)
    return result


def behavior_checks(client, out, temperature=0):
    out.mkdir(parents=True, exist_ok=True)
    simple = {'model': 'radiance-swift', 'temperature': temperature, 'max_tokens': 128,
              'reasoning_effort': 'none', 'cache_prompt': False, 'stream': False}
    natural = run_case(client, out, 'natural-stop', dict(simple, messages=[
        {'role': 'user', 'content': 'Reply with exactly OK and nothing else.'}]))
    stopped = run_case(client, out, 'string-stop', dict(simple, stop=['7'], messages=[
        {'role': 'user', 'content': 'Count from 1 to 20, one number per line. No other text.'}]))
    tools = [{'type': 'function', 'function': {'name': 'record_value', 'strict': True,
              'parameters': {'type': 'object', 'properties': {'value': {'type': 'integer'}},
                             'required': ['value'], 'additionalProperties': False}}}]
    tool_body = dict(simple, tools=tools, tool_choice='required', parallel_tool_calls=False,
                     messages=[{'role': 'user', 'content': 'Call record_value with value 42.'}])
    run_case(client, out, 'minimal-tool', tool_body, False)
    choice = json.loads((out / 'minimal-tool/response.json').read_text())['choices'][0]
    calls = choice['message'].get('tool_calls', [])
    tool_valid = (choice['finish_reason'] == 'tool_calls' and len(calls) == 1 and
                  calls[0]['function']['name'] == 'record_value' and
                  json.loads(calls[0]['function']['arguments']) == {'value': 42})
    continuation = run_case(client, out, 'continuation', dict(simple, messages=[
        {'role': 'user', 'content': 'What is 6 times 7? Reply with the number only.'},
        {'role': 'assistant', 'content': '42'},
        {'role': 'user', 'content': 'And 7 times 8? Reply with the number only.'}]))
    checks = {'natural_finish_stop': natural['finish_reason'] == 'stop',
              'string_finish_stop': stopped['finish_reason'] == 'stop',
              'minimal_tool_valid': tool_valid,
              'continuation_finish_stop': continuation['finish_reason'] == 'stop'}
    write_json(out / 'behavior-checks.json', checks)
    if not all(checks.values()):
        raise RuntimeError(f'Behavior check failed: {checks}')
    return checks


def stop_child(child):
    if child is None or child.poll() is not None:
        return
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=tuple(SUITES), required=True)
    args = parser.parse_args()
    suite = SUITES[args.suite]
    variants = suite['variants']
    out = ROOT / 'experiments/megacapybara/results' / suite['out']
    os.umask(0o077)
    with LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if subprocess.check_output(['systemctl', 'is-active', 'llama-swap.service'], text=True).strip() != 'active':
            raise RuntimeError('Expected llama-swap active before batch')
        live = Client('http://127.0.0.1:18517')
        before_info, before_stats = idle(live)
        for name, expected in PINNED.items():
            if sha256(BUILD / name) != expected:
                raise RuntimeError(f'Reviewed artifact changed: {name}')
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(out / 'live-before-info.json', before_info)
        write_json(out / 'live-before-stats.json', before_stats)
        (out / 'live-before').mkdir()
        snapshot(live, out / 'live-before')
        receipt = {'authorized_service_stop': True, 'service_stays_stopped_between_variants': True,
                   'suite': args.suite, 'kinds': suite['kinds'],
                   'variants': variants, 'artifact_sha256': PINNED,
                   'runner_sha256': sha256(__file__), 'restored': False,
                   'original_cached_tokens': before_stats['kv_tokens_cached']}
        started = time.monotonic()
        child = None
        stop_attempted = False
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            stop_attempted = True
            print('Stopping llama-swap once for serial edge-scale batch', flush=True)
            service('stop', out)
            if subprocess.run(['systemctl', 'is-active', '--quiet', 'llama-swap.service']).returncode == 0:
                raise RuntimeError('llama-swap is unexpectedly still active')
            for variant in variants:
                variant_out = out / variant['name']
                variant_out.mkdir(mode=0o700)
                client = Client(f"http://127.0.0.1:{variant['port']}")
                env = dict(os.environ, RADIANCE_HOME=f'{BUILD}/radiance_home',
                           LD_LIBRARY_PATH='/opt/rocm/core-10.0/lib')
                for key in ('RADIANCE_DEBUG_DFLASH_FIRST_REJECTION',
                            'RADIANCE_EXP_DFLASH_UNARY_ONLY', 'RADIANCE_EXP_DFLASH_EDGE_SCALE',
                            'RADIANCE_EXP_DFLASH_SELECTOR_TOPK', 'RADIANCE_EXP_DFLASH_COUPLE',
                            'RADIANCE_DEBUG_DFLASH_STRICT_BIND', 'RADIANCE_DEBUG_DFLASH_FOREST_DIR',
                            'RADIANCE_DEBUG_DFLASH_FOREST_AFTER'):
                    env.pop(key, None)
                env['RADIANCE_EXP_DFLASH_UNARY_ONLY'] = '0'
                env['RADIANCE_EXP_DFLASH_EDGE_SCALE'] = scale_text(variant)
                if variant.get('topk', 16) != 16:
                    env['RADIANCE_EXP_DFLASH_SELECTOR_TOPK'] = str(variant['topk'])
                if variant.get('coupled'):
                    env['RADIANCE_EXP_DFLASH_COUPLE'] = '1'
                    env['RADIANCE_DEBUG_DFLASH_STRICT_BIND'] = '1'
                if variant.get('forest_capture'):
                    capture_dir = variant_out / 'forest-captures'
                    capture_dir.mkdir(mode=0o700)
                    env['RADIANCE_DEBUG_DFLASH_FOREST_DIR'] = str(capture_dir)
                    env['RADIANCE_DEBUG_DFLASH_FOREST_AFTER'] = str(variant.get('forest_after', 64))
                cmd = command(variant['port'])
                write_json(variant_out / 'launch.json', {'command': cmd, 'edge_scale': variant['scale'],
                           'max_tokens': variant['max_tokens'], 'behavior': variant['behavior'],
                           'dflash_coupling': bool(variant.get('coupled'))})
                print(f"Launching {variant['name']} at edge scale {scale_text(variant)}", flush=True)
                try:
                    with (variant_out / 'server.stdout').open('wb') as stdout, \
                         (variant_out / 'server.stderr').open('wb') as stderr:
                        child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                        ready(client, child)
                        (variant_out / 'audit').mkdir()
                        validate_candidate(client, child, variant_out, variant.get('topk', 16),
                                           bool(variant.get('coupled')))
                        modes = variant.get('modes', suite.get('modes', (('sampled', 1.0), ('greedy', 0.0))))
                        for kind in variant.get('kinds', suite['kinds']):
                            run_case(client, variant_out, f'warm-{kind}', request_body(kind, 1, 32, 1.0))
                            for label, temperature in modes:
                                body, _ = fixture(client, kind, 2048, variant['max_tokens'], temperature)
                                run_case(client, variant_out, f'{kind}-{label}', body)
                        marker = scale_marker(variant)
                        if marker not in (variant_out / 'server.stderr').read_text():
                            raise RuntimeError(f'{variant["name"]}: edge-scale marker missing')
                        if variant.get('coupled') and 'DFlash2 coupled verify completed:' not in \
                                (variant_out / 'server.stderr').read_text():
                            raise RuntimeError('No completed coupled DFlash2 device verification')
                        if variant.get('coupled'):
                            coverage = [tuple(map(int, groups)) for groups in re.findall(
                                r'dflash_coupling_coverage step=(\d+) drafts=(\d+) bound=(\d+)',
                                (variant_out / 'server.stderr').read_text())]
                            write_json(variant_out / 'coupling-coverage.json', {
                                'steps':len(coverage), 'draft_rows':sum(x[1] for x in coverage),
                                'bound_rows':sum(x[2] for x in coverage),
                                'all_rows_bound':bool(coverage) and all(x[1] == x[2] for x in coverage)})
                            if not coverage or any(x[1] != x[2] for x in coverage):
                                raise RuntimeError('DFlash2 proposal coupling coverage incomplete')
                        if variant.get('topk', 16) != 16:
                            topk_marker = f"experimental DFlash2 selector top-k {variant['topk']} enabled"
                            if topk_marker not in (variant_out / 'server.stderr').read_text():
                                raise RuntimeError(f'{variant["name"]}: selector top-k marker missing')
                        if variant['behavior']:
                            receipt[f"{variant['name']}_behavior_checks"] = behavior_checks(client, variant_out)
                        if variant.get('sampled_behavior'):
                            receipt[f"{variant['name']}_sampled_behavior_checks"] = behavior_checks(
                                client, variant_out / 'sampled-behavior', temperature=1.0)
                        if variant.get('forest_capture'):
                            captures = sorted((variant_out / 'forest-captures').glob('*.json'))
                            if len(captures) != len(variant.get('kinds', suite['kinds'])):
                                raise RuntimeError('Expected exactly one forest capture per fixture')
                            shadow_cmd = [sys.executable, str(ROOT / 'experiments/megacapybara/forest_shadow.py'),
                                '--base', client.base, '--captures', str(variant_out / 'forest-captures'),
                                '--out', str(variant_out / 'forest-shadow'), '--max-captures', '3',
                                '--seeds', str(variant.get('forest_seeds', 2)),
                                '--max-oracle-calls', str(variant.get('forest_oracle_cap', 500)), '--lock-held-by-parent',
                                '--eos-token', '248044', '--eos-token', '248046']
                            with (variant_out / 'forest-shadow.stdout').open('w') as shadow_out, \
                                 (variant_out / 'forest-shadow.stderr').open('w') as shadow_err:
                                subprocess.run(shadow_cmd, cwd=ROOT, stdout=shadow_out, stderr=shadow_err,
                                               timeout=1200, check=True)
                        idle(client)
                        (variant_out / 'final-audit').mkdir()
                        snapshot(client, variant_out / 'final-audit')
                        write_json(variant_out / 'final-stats.json', client.get('/stats'))
                finally:
                    stop_child(child)
                    child = None
        except BaseException as exc:
            receipt['error'] = repr(exc)
            raise
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            try:
                stop_child(child)
            except BaseException as exc:
                receipt['cleanup_error'] = repr(exc)
            try:
                if stop_attempted:
                    print('Restoring llama-swap once after the serial batch', flush=True)
                    service('start', out)
                    write_json(out / 'router-load.json', router_load())
                    ready(live)
                    (out / 'live-restored').mkdir()
                    snapshot(live, out / 'live-restored')
                    original = json.loads((out / 'live-before/identity.json').read_text())['resident_processes']
                    restored = json.loads((out / 'live-restored/identity.json').read_text())['resident_processes']
                    def signature(processes):
                        if len(processes) != 1:
                            raise RuntimeError('Expected exactly one resident process')
                        return processes[0]['mapped_executable_sha256'], processes[0]['plugins']
                    if signature(original) != signature(restored):
                        raise RuntimeError('Restored executable/plugin identities changed')
                    old_graph = json.loads((out / 'live-before/graph.json').read_text())
                    new_graph = json.loads((out / 'live-restored/graph.json').read_text())
                    if declaration_signature(old_graph) != declaration_signature(new_graph):
                        raise RuntimeError('Restored graph route/config differs from original')
                    health = {'model': 'radiance-swift', 'messages': [
                              {'role': 'user', 'content': 'Reply with exactly READY.'}],
                              'temperature': 0, 'max_tokens': 32, 'reasoning_effort': 'none',
                              'cache_prompt': False}
                    measure(live, health, out / 'restored-inference')
                    receipt['restored'] = True
                    print('Production model restored; inference check passed', flush=True)
            except BaseException as exc:
                receipt['restore_error'] = repr(exc)
                raise
            finally:
                receipt['elapsed_s'] = time.monotonic() - started
                write_json(out / 'batch-receipt.json', receipt)


if __name__ == '__main__':
    main()
