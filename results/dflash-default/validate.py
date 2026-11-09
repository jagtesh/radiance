"""Validate the actual migration receipts and resolve every updated profile."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.dflash.modes import MODE_OPTIONS, flags

receipt = sorted(p for p in Path(__file__).parent.iterdir() if (p/'selection.json').is_file())[-1]
selection = json.loads((receipt/'selection.json').read_text())
resolved = []


def without_deployment(profile):
    profile = json.loads(json.dumps(profile))
    command = profile['command']
    result, i = [], 1
    while i < len(command):
        if command[i] in MODE_OPTIONS | {'--kernels'}:
            i += 2
        else:
            result.append(command[i])
            i += 1
    profile['command'] = result
    profile['environment'].pop('RADIANCE_HOME', None)
    return profile


for name in selection['profiles']:
    if not name.endswith('.json'):
        continue
    before = json.loads((receipt/'before'/name).read_text())
    after = json.loads((ROOT/name).read_text())
    assert without_deployment(before) == without_deployment(after), name
    command = after['command']
    for option, value in zip(flags('df16')[::2], flags('df16')[1::2]):
        assert command.count(option) == 1 and command[command.index(option)+1] == value, name
    assert '--dflash-mode' not in command and '--dflash-tree-nodes' not in command
    result = subprocess.check_output([str(ROOT/'build/llama-swap/venv/bin/python'),
        '-m', 'inference_service', '--config', str(ROOT/name), '--port', '18599', '--check'],
        cwd=ROOT, text=True)
    resolved.append({'profile': name, 'resolved': json.loads(result)})
(Path(__file__).parent/'validation/resolved-profiles.json').write_text(json.dumps(resolved, indent=2)+'\n')
print(f'{len(resolved)} profiles: non-deployment fields preserved, unique DF16 flags, wrapper checks passed')
