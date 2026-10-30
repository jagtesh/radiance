#!/usr/bin/env python3
"""Serial full-model DFlash2 protocol comparison using the reviewed artifact manifest."""
import json
from pathlib import Path
import edge_batch_window as batch

batch.PINNED = json.loads((Path(__file__).parent / 'logic-artifacts.json').read_text())
for label, tokens, kinds, repetitions in (
        ('logic-screen', 384, ('code','prose','thinking','tool'), 1),
        ('logic-full', 1024, ('code','prose','thinking','tool'), 1),
        ('logic-repeat', 1024, ('code','prose','thinking','tool'), 2)):
    variants = []
    for rep in range(repetitions):
        # Repeat reverses order, giving ABBA across two matched pairs.
        for coupled in ((False,True) if rep % 2 == 0 else (True,False)):
            name = ('coupled' if coupled else 'agreement') + (f'-{rep+1}' if repetitions > 1 else '')
            variants.append({'name':name, 'scale':'1', 'topk':16, 'coupled':coupled,
                             'max_tokens':tokens, 'behavior':coupled,
                             'sampled_behavior':coupled and label == 'logic-repeat',
                             'port':18600 + len(variants)})
    batch.SUITES[label] = {'out':f'20261030-e5-{label}', 'kinds':kinds, 'variants':tuple(variants)}

# Captures/shadow replays are explicitly excluded from the throughput pair.
batch.SUITES['logic-full']['variants'] += ({
    'name':'forest-capture', 'scale':'1', 'topk':16, 'coupled':True,
    'max_tokens':128, 'behavior':False, 'port':18604, 'forest_capture':True,
    'kinds':('code','prose','thinking'), 'modes':(('sampled',1.0),),
},)
batch.SUITES['forest-only'] = {
    'out':'20261030-e5-forest-shadow', 'kinds':('code','prose','thinking'),
    'variants':(batch.SUITES['logic-full']['variants'][-1],),
}
batch.SUITES['forest-retry'] = {
    **batch.SUITES['forest-only'], 'out':'20261030-e5-forest-shadow-retry',
}
batch.SUITES['logic-repeat']['variants'] += ({
    **batch.SUITES['logic-full']['variants'][-1],
    'name':'forest-late', 'max_tokens':640, 'forest_after':512,
    'forest_seeds':16, 'forest_oracle_cap':1500,
},)

if __name__ == '__main__':
    batch.main()
