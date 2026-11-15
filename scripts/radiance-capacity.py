#!/usr/bin/env python3
"""What every resident engine can take right now: its queue and its memory, in one JSON snapshot.

The radiance-side replacement for the router's old `/capacity` aggregator (a patch to llama-swap,
dropped with the return to upstream). The engines list themselves on the memory manager's board
(radiance.conf mem-state-dir, default /dev/shm/radiance-mem/board.json); this asks each one directly
on loopback for `/capacity` (queue: in_flight, queue_cap, waiting, max_waiting) and `/admin/mem`
(memory tiers), and lists the router's other models as not loaded. It never starts a model, sends
no inference and needs no API key. Like the engines' own reports it is a snapshot, not a
reservation: an engine past its bound answers 429 with Retry-After.

    radiance-capacity.py            one JSON object
    radiance-capacity.py --brief    one line per model
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import radiance_profiles


def board_path():
    directory = radiance_profiles.settings(None, ROOT).get('--mem-state-dir', '/dev/shm/radiance-mem')
    return Path(directory) / 'board.json'


def get(port, path, timeout):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=timeout) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def router_models():
    try:
        import yaml
        config = yaml.safe_load((ROOT / 'runtime/llama-swap/active.yaml').read_text())
        return sorted(config.get('models') or {})
    except Exception:
        return []


def snapshot(timeout=0.75):
    path = board_path()
    try:
        board = json.loads(path.read_text())
    except (OSError, ValueError):
        board = {'engines': []}
    models = []
    seen = set()
    vram = None
    for engine in board.get('engines', []):
        port = engine.get('port')
        entry = {'model': engine.get('model'), 'kind': engine.get('kind'), 'state': engine.get('state'),
                 'pid': engine.get('pid'), 'port': port, 'in_flight': engine.get('in_flight')}
        capacity = get(port, '/capacity', timeout) if port else None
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
        mem = get(port, '/admin/mem', timeout) if port else None
        if mem is not None:
            tiers = mem.get('tiers') or {}
            own = (tiers.get('vram') or {}).get('self') or {}
            entry['vram'] = {k: own.get(k) for k in ('committed', 'slack', 'kv_idle', 'weights') if k in own}
            entry['admission'] = mem.get('admission')
            if vram is None and 'vram' in tiers:
                vram = {k: tiers['vram'].get(k) for k in ('capacity', 'free', 'headroom', 'level')}
        models.append(entry)
        seen.add(engine.get('model'))
    for name in router_models():
        if name not in seen:
            models.append({'model': name, 'state': 'not_loaded'})
    return {'observed_at_unix': int(time.time()), 'snapshot_only': True, 'board': str(path),
            'vram': vram, 'claims': len(board.get('claims') or []), 'models': models}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--brief', action='store_true', help='one line per model')
    args = parser.parse_args()
    data = snapshot()
    if not args.brief:
        print(json.dumps(data, indent=2))
        return
    gib = 1 << 30
    if data['vram']:
        print(f"vram free {data['vram']['free'] / gib:.1f} GiB of {data['vram']['capacity'] / gib:.1f} GiB, "
              f"pressure {data['vram']['level']}, claims {data['claims']}")
    for m in data['models']:
        if m['state'] == 'not_loaded':
            print(f"{m['model']:<20} not loaded")
            continue
        committed = (m.get('vram') or {}).get('committed')
        print(f"{m['model']:<20} {m['state']:<8} pid {m['pid']} port {m['port']} "
              f"in_flight {m.get('in_flight')} waiting {m.get('waiting')} free_slots {m.get('free_slots')}"
              + (f" vram {committed / gib:.1f} GiB" if committed else ''))


if __name__ == '__main__':
    main()
