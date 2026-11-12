#!/usr/bin/env python3
"""Stage uncapped chat output and periodic reasoning guidance; never restart services."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def configure(command, start, interval):
    command = list(command)
    values = {'--default-max-tokens': 'auto', '--max-tokens-cap': '0',
              '--thinking-wrapup': 'on',
              '--thinking-wrapup-start': str(start), '--thinking-wrapup-interval': str(interval)}
    while "--thinking-token-budget" in command:
        i = command.index("--thinking-token-budget")
        del command[i:i+2]
    for flag, value in values.items():
        while flag in command:
            i = command.index(flag)
            del command[i:i+2]
        command += [flag, value]
    return command

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime', required=True, type=Path)
    ap.add_argument('--start', type=int, default=8000)
    ap.add_argument('--interval', type=int, default=1000)
    args = ap.parse_args()
    if args.start < 1 or args.interval < 1:
        ap.error('start and interval must be positive')
    runtime = args.runtime.resolve().relative_to(ROOT)
    paths = sorted((ROOT/'deploy/llama-swap/profiles').glob('*.json'))
    paths += sorted((ROOT/'runtime/llama-swap/modes').glob('**/*.json'))
    updated = []
    for path in paths:
        p = json.loads(path.read_text())
        if p.get('kind') != 'radiance' or not p.get('enabled', True):
            continue
        if p.get('command', [''])[0] != '{root}/'+str(runtime/'bin/radiance'):
            continue
        p['command'] = configure(p['command'], args.start, args.interval)
        path.write_text(json.dumps(p, indent=2)+'\n')
        updated.append(str(path.relative_to(ROOT)))
    print(json.dumps({'runtime': str(runtime), 'default_max_tokens': 'auto', 'max_tokens_cap': 0,
                      'thinking_token_budget': -1, 'reminder_start': args.start,
                      'reminder_interval': args.interval, 'profiles': updated}, indent=2))

if __name__ == '__main__':
    main()
