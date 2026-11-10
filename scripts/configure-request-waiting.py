#!/usr/bin/env python3
"""Stage wait-based admission in file profiles; never restart a service."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, help='matched native release with --admission-policy support')
    args = parser.parse_args()
    runtime = args.runtime.resolve().relative_to(ROOT) if args.runtime else None
    updated = []
    paths = sorted((ROOT/'deploy/llama-swap/profiles').glob('*.json'))
    paths += sorted((ROOT/'build/llama-swap/modes').rglob('*.json'))
    for path in paths:
        profile = json.loads(path.read_text())
        if profile.get('kind') in ('pytorch', 'comfyui'):
            profile['queue'].update(overflow_policy='wait', wait_timeout=0)
        elif runtime and profile.get('kind') == 'radiance' and profile['command'][0] == '{root}/'+str(runtime/'bin/radiance'):
            command = profile['command']
            while '--admission-policy' in command:
                index = command.index('--admission-policy')
                del command[index:index+2]
            command += ['--admission-policy', 'wait']
        else:
            continue
        after = json.dumps(profile, indent=2)+'\n'
        if after != path.read_text():
            path.write_text(after)
            updated.append(str(path.relative_to(ROOT)))
    print(json.dumps({'updated': updated, 'restarted': False}, indent=2))


if __name__ == '__main__':
    main()
