#!/usr/bin/env python3
"""What every model can take right now: its queue and its memory, in one JSON snapshot.

radiance manager knows every model and its worker: this asks it for `/manager/status` (state, pid,
port, in-flight count and limit of every served model, the pool and the arbiter) and `/running`,
then asks each running worker directly on loopback for `/capacity` (queue: in_flight, queue_cap,
waiting, max_waiting) and `/admin/mem` (memory tiers; the engine answers it on loopback only, so it
is never asked through the manager). It never starts a model and sends no inference. The manager's
API key is read from the api-keys-file radiance.conf names and is never printed. Like the engines'
own reports it is a snapshot, not a reservation: a model past its bound answers 429 with
Retry-After.

    radiance-capacity.py            one JSON object
    radiance-capacity.py --brief    one line per model
    radiance-capacity.py --config PATH --manager URL
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import manager_client  # noqa: E402


def get(port, path, timeout):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=timeout) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def snapshot(client, timeout=0.75):
    status = client.get('/manager/status')
    running = {r['model']: r for r in client.get('/running').get('running', [])}
    models, vram = [], None
    for w in status.get('workers', []):
        entry = {k: w.get(k) for k in ('model', 'use', 'state', 'pid', 'port', 'in_flight', 'held', 'limit', 'starts')}
        port = w.get('port')
        if w.get('state') == 'stopped' or not port:
            entry['state'] = w.get('state') or 'stopped'
            models.append(entry)
            continue
        if w['model'] in running:
            entry['proxy'] = running[w['model']].get('proxy')
        capacity = get(port, '/capacity', timeout)
        if capacity is not None:
            for key in ('in_flight', 'queue_cap', 'max_num_seqs', 'waiting', 'max_waiting',
                        'admission_policy', 'retry_after_seconds'):
                if key in capacity:
                    entry[key] = capacity[key]
            if 'queue_cap' in capacity and 'max_waiting' in capacity:
                used = (capacity.get('in_flight') or 0) + (capacity.get('waiting') or 0)
                entry['free_slots'] = max(0, capacity['queue_cap'] + capacity['max_waiting'] - used)
        else:
            entry['error'] = 'engine /capacity unavailable'
        mem = get(port, '/admin/mem', timeout)
        if mem is not None:
            tiers = mem.get('tiers') or {}
            own = (tiers.get('vram') or {}).get('self') or {}
            entry['vram'] = {k: own.get(k) for k in ('committed', 'slack', 'kv_idle', 'weights') if k in own}
            entry['admission'] = mem.get('admission')
            if vram is None and 'vram' in tiers:
                vram = {k: tiers['vram'].get(k) for k in ('capacity', 'free', 'headroom', 'level')}
        models.append(entry)
    manager = status.get('manager') or {}
    return {'observed_at_unix': int(time.time()), 'snapshot_only': True, 'manager_url': client.url,
            'vram': vram, 'manager': {k: manager.get(k) for k in ('pid', 'protocol', 'pool', 'arbiter', 'vram_blocks')
                                      if k in manager},
            'models': models}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--brief', action='store_true', help='one line per model')
    manager_client.add_arguments(parser)
    args = parser.parse_args()
    try:
        data = snapshot(manager_client.from_args(args))
    except manager_client.ManagerError as error:
        raise SystemExit(f'radiance-capacity: {error}')
    if not args.brief:
        print(json.dumps(data, indent=2))
        return
    gib = 1 << 30
    if data['vram']:
        print(f"vram free {data['vram']['free'] / gib:.1f} GiB of {data['vram']['capacity'] / gib:.1f} GiB, "
              f"pressure {data['vram']['level']}")
    for m in data['models']:
        if m['state'] == 'stopped' or not m.get('port'):
            print(f"{m['model']:<20} {m['state']}")
            continue
        committed = (m.get('vram') or {}).get('committed')
        print(f"{m['model']:<20} {m['state']:<8} pid {m['pid']} port {m['port']} "
              f"in_flight {m.get('in_flight')} waiting {m.get('waiting')} free_slots {m.get('free_slots')}"
              + (f" vram {committed / gib:.1f} GiB" if committed else ''))


if __name__ == '__main__':
    main()
