#!/usr/bin/env python3
"""Run one bounded native fixture while the resident server is idle.

The lock coordinates our experiments only. Polling detects (but cannot prevent)
traffic from other clients; any such overlap invalidates the measurement.
Only direct, non-forking fixture executables are supported.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from run import Client, LOCK, ROOT, idle, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', default='http://127.0.0.1:18517')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('a native fixture command is required after --')
    client = Client(args.base)
    with LOCK.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before_info, before_stats = idle(client)
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / 'before-info.json', before_info)
        write_json(args.out / 'before-stats.json', before_stats)
        receipt = {'command': command, 'cwd': str(ROOT),
                   'inputs': [{'path': p, 'sha256': sha256(p)} for p in command
                              if Path(p).is_file() and Path(p).stat().st_size < 1 << 30],
                   'runtime_library_path': '/opt/rocm/core-10.0/lib',
                   'valid_serial_interval': False}
        # Do not save the ambient environment: it may contain credentials.
        env = dict(os.environ, LD_LIBRARY_PATH='/opt/rocm/core-10.0/lib')
        started = time.monotonic()
        child = None
        try:
            with (args.out / 'stdout.jsonl').open('w') as stdout, (args.out / 'stderr.txt').open('w') as stderr:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                while child.poll() is None:
                    _, stats = idle(client)
                    if stats['total_requests'] != before_stats['total_requests']:
                        raise RuntimeError('External request detected; fixture interval invalid')
                    if time.monotonic() - started > args.timeout:
                        raise TimeoutError('Native fixture exceeded its time budget')
                    time.sleep(0.25)
                receipt['returncode'] = child.returncode
            after_info, after_stats = idle(client)
            write_json(args.out / 'after-info.json', after_info)
            write_json(args.out / 'after-stats.json', after_stats)
            if after_stats['total_requests'] != before_stats['total_requests']:
                raise RuntimeError('External request detected; fixture interval invalid')
            receipt['valid_serial_interval'] = True
            receipt['cached_tokens_before_after'] = [before_stats['kv_tokens_cached'], after_stats['kv_tokens_cached']]
        except BaseException as exc:
            receipt['error'] = str(exc)
            raise
        finally:
            try:
                if child is not None and child.poll() is None:
                    try:
                        child.terminate()
                    except ProcessLookupError:
                        pass  # Exited between poll and terminate; still reap it.
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            except Exception as exc:
                receipt['cleanup_error'] = str(exc)
                if 'error' not in receipt:
                    raise
            finally:
                receipt['elapsed_s'] = time.monotonic() - started
                write_json(args.out / 'receipt.json', receipt)
        return receipt['returncode']


if __name__ == '__main__':
    raise SystemExit(main())
