#!/usr/bin/env python3
"""Prepare a matched DF16 coupling comparison, with no service actions."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/dflash-coupling16'
RUNTIME = 'runtime/releases/dflash-df16-coupling16-abi37-20261109'


def main():
    OUT.mkdir(exist_ok=True)
    profile = json.loads((ROOT/'tools/dflash/profiles/decode-df16.json').read_text())
    profile['command'][0] = '{root}/'+RUNTIME+'/bin/radiance'
    profile['environment']['RADIANCE_HOME'] = '{root}/'+RUNTIME+'/radiance_home'
    command = profile['command']
    command[command.index('--max-model-len')+1] = '98304'
    command[command.index('--checkpoint-interval')+1] = '2048'
    command += ['--draft-window', 'fixed', '--draft-ngram-max', '0']
    for coupling in ('off', 'on'):
        p = copy.deepcopy(profile)
        p['id'] = 'df16-coupling-'+coupling
        p['command'] += ['--draft-coupling', coupling]
        (OUT/f'profile-{coupling}.json').write_text(json.dumps(p, indent=2)+'\n')
    base = json.loads((ROOT/'tools/dflash/current-main-sampling.json').read_text())
    base.update(base_url='http://127.0.0.1:18260', output_tokens=512, cache_prompt=True,
                require_cache_hit=True, warmup_tokens=32, enable_thinking=False,
                purpose='Matched DF16 coupling off/on, greedy control and sampled decode; cached prefill excluded.')
    for context, repeats in ((5000, 3), (70000, 1)):
        suite = copy.deepcopy(base)
        suite.update(prompt_tokens=context, repeats=repeats, coupling_postchecks=context == 70000)
        (OUT/f'suite-{context}.json').write_text(json.dumps(suite, indent=2)+'\n')
    plan = {'runtime': RUNTIME, 'profiles': ['off', 'on'],
            'screens': [{'context': 5000, 'output': 512, 'repeats': 3},
                        {'context': 70000, 'output': 512, 'repeats': 1}],
            'tasks': ['code-cache', 'reason-schedule'], 'temperatures': [0, 1],
            'service_action_required': 'Stop router once, run isolated children serially, restore router and Swift in finally.',
            'cache_impact': 'Resident Swift KV is lost on unload; test prefixes reuse only within each child.',
            'defaults_changed': False}
    (OUT/'plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
