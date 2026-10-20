#!/usr/bin/env python3
"""Explicit live HTTP disconnect/recovery fixture. Does not manage services or launch servers.

First record on a baseline server, then run against the candidate using that exact request body.
No inference occurs unless a reference or run subcommand is explicitly invoked by a coordinator.
"""
import argparse
import hashlib
import http.client
import importlib.util
import json
import re
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cancel_bench', HERE / 'bench.py')
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def disconnect_count(base):
    req = urllib.request.Request(base + '/metrics', headers={'Authorization':'Bearer local'})
    with urllib.request.urlopen(req, timeout=10) as response:
        text = response.read().decode()
    values = [float(m.group(1)) for m in re.finditer(r'^radiance:client_disconnect_total(?:\{[^\n]*\})?\s+([0-9.eE+-]+)', text, re.M)]
    return sum(values) if values else None


def disconnect_request(base, body, after_tokens):
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme != 'http' or parsed.username or parsed.password:
        raise ValueError('Fixture requires an HTTP coordinator endpoint without URL credentials')
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=600)
    response = None
    tokens = 0
    first_ns = None
    start = time.monotonic_ns()
    try:
        conn.request('POST', (parsed.path.rstrip('/') or '') + '/completion', body=json.dumps(body),
                     headers={'Content-Type':'application/json','Authorization':'Bearer local'})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError('Cancellation request HTTP status ' + str(response.status))
        while True:
            line = response.readline()
            if not line:
                raise RuntimeError('Stream closed before cancellation threshold')
            if not line.startswith(b'data: '): continue
            data = line[6:].strip()
            if data == b'[DONE]': raise RuntimeError('Request finished before actual disconnect')
            event = json.loads(data)
            if event.get('stop'): raise RuntimeError('Request reached final response before disconnect')
            if event.get('tokens') or event.get('content'):
                if first_ns is None: first_ns = time.monotonic_ns()
                tokens += len(event.get('tokens', []))
                if tokens >= after_tokens:
                    # Closing the response alone can retain a socket in HTTPConnection. Shut down
                    # the actual transport first, without waiting for any server acknowledgement.
                    actual_socket = conn.sock
                    if actual_socket is None and response.fp is not None:
                        actual_socket = response.fp.raw._sock
                    if actual_socket is None: raise RuntimeError('Cannot prove socket shutdown')
                    disconnected_ns = time.monotonic_ns()
                    actual_socket.shutdown(socket.SHUT_RDWR)
                    actual_socket.close()
                    return dict(started_ns=start, first_token_ns=first_ns,
                                disconnected_ns=disconnected_ns, tokens_received=tokens,
                                socket_shutdown=True, final_response_received=False)
    finally:
        if response is not None: response.close()
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    ref = sub.add_parser('reference', help='Run one baseline reference request')
    ref.add_argument('--url', default='http://127.0.0.1:18080')
    ref.add_argument('--out', type=Path, required=True)
    ref.add_argument('--prompt-tokens', type=int, default=8192)
    ref.add_argument('--output-tokens', type=int, default=128)
    run = sub.add_parser('run', help='Disconnect requests and immediately submit exact recovery requests')
    run.add_argument('--url', default='http://127.0.0.1:18080')
    run.add_argument('--reference', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--server-log', type=Path)
    run.add_argument('--repeats', type=int, default=5)
    run.add_argument('--cancel-after-tokens', type=int, default=8)
    args = p.parse_args()
    if args.out.exists(): raise RuntimeError('Output exists; preserve evidence using a new path')
    if bench.http(args.url, '/health').get('in_flight', 0):
        raise RuntimeError('Server has active requests; coordinator must isolate this fixture')
    if args.mode == 'reference':
        prompt = bench.workload(args.url, 'code', args.prompt_tokens, 'cancel-recovery-fixed')
        body = dict(prompt=prompt,n_predict=args.output_tokens,temperature=0,seed=42,
                    ignore_eos=True,stream=True,top_k=20,top_p=0.95,cache_prompt=True)
        result = bench.request(args.url, body, 'cancel-recovery-reference', 0)
        if not result.get('ok') or not result.get('tokens'): raise RuntimeError('Reference request failed')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, dict(body=body, result=result,
             note='Fixed neutral synthetic prompt; recorded with coordinator-selected baseline binary/flag.'))
        return
    if args.repeats < 1 or args.cancel_after_tokens < 1: raise ValueError('Positive repetitions and threshold required')
    reference = json.loads(args.reference.read_text())
    body = reference['body']
    if not reference['result'].get('ok') or not reference['result'].get('tokens'):
        raise ValueError('Successful nonempty baseline reference required')
    args.out.mkdir(parents=True)
    save(args.out/'reference-proof.json', dict(reference=str(args.reference.resolve()),
        reference_file_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        expected_prompt_sha256=hashlib.sha256(str(body['prompt']).encode()).hexdigest(),
        expected_tokens=reference['result']['tokens']))
    trials = []
    for i in range(args.repeats):
        trial = dict(index=i)
        before_disconnects = disconnect_count(args.url)
        before_log = args.server_log.stat().st_size if args.server_log and args.server_log.exists() else None
        before_stats = bench.http(args.url, '/stats')
        cancelled_body = dict(body, prompt=f'Cancellation trial {i:04d}.\n'+body['prompt'], n_predict=4096)
        try:
            trial['disconnect'] = disconnect_request(args.url, cancelled_body, args.cancel_after_tokens)
            # Deliberately no idle polling, metrics call or file I/O between disconnect and this
            # request: admission/recovery must cope while the old generation is being cancelled.
            submitted_ns = time.monotonic_ns()
            recovery = bench.request(args.url, dict(body), 'cancel-recovery', i)
            trial['recovery_submitted_ns'] = submitted_ns
            trial['disconnect_to_recovery_submit_ms'] = (submitted_ns-trial['disconnect']['disconnected_ns'])/1e6
            trial['recovery'] = recovery
            trial['prompt_match'] = recovery.get('prompt_sha256') == reference['result'].get('prompt_sha256')
            trial['exact_reference_tokens'] = bool(recovery.get('ok')) and trial['prompt_match'] and recovery.get('tokens') == reference['result']['tokens']
        except Exception as exc:
            trial['error'] = str(exc)
        trial['disconnect_count_before'] = before_disconnects
        try:
            trial['disconnect_count_after'] = disconnect_count(args.url)
        except Exception as exc:
            trial['disconnect_count_after'] = None
            trial['metrics_after_error'] = str(exc)
        trial['server_observed_disconnect'] = before_disconnects is not None and trial['disconnect_count_after'] is not None and trial['disconnect_count_after'] > before_disconnects
        trial['stats_before'] = before_stats
        try:
            trial['stats_after'] = bench.http(args.url, '/stats')
        except Exception as exc:
            trial['stats_after'] = {'error':str(exc)}
        if before_log is not None:
            with args.server_log.open('rb') as f:
                f.seek(before_log)
                lines = f.read().decode(errors='replace').splitlines()
            relevant = [line for line in lines if 'EXPERIMENT block_device ' in line or 'acceptance disagrees' in line or 'identity/shape mismatch' in line]
            trial['proposal_log_lines'] = relevant
            trial['held_proposal_drain_observed'] = any('block_device drain ' in line for line in relevant)
        trial['gpu_query_running_at_disconnect_proven'] = False
        trials.append(trial)
        save(args.out/f'trial-{i}.json', trial)
        save(args.out/'summary.json', dict(trials=trials,
            all_socket_disconnects=all(t.get('disconnect',{}).get('socket_shutdown',False) for t in trials),
            all_server_observed_disconnects=all(t.get('server_observed_disconnect',False) for t in trials),
            all_recovery_tokens_exact=all(t.get('exact_reference_tokens',False) for t in trials),
            limitations=['Request IDs are not mapped to transport log IDs. A drain proves a held proposal was drained during the isolated trial, not that its GPU query was still executing at disconnect.',
                         'Real HTTP socket disconnect and immediate new request are exercised; GPU timing of cancellation is nondeterministic.',
                         'Reference must come from the matching baseline binary/parameters; no service or binary management is done by this script.']))
    if not all(t.get('exact_reference_tokens') and t.get('server_observed_disconnect') for t in trials):
        raise SystemExit('Cancellation/recovery proof incomplete; inspect saved trials')


if __name__ == '__main__': main()
