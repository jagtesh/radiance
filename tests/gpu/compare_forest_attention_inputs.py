#!/usr/bin/env python3
"""Compare logical inputs from paired chain/tree serving captures."""
import argparse
import json
from pathlib import Path
import numpy as np
from forest_nine_attention import bf_float, FP8


def difference(x,y):
    return {'exact':bool(np.array_equal(x,y)), 'different_elements':int(np.count_nonzero(x!=y)),
            'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),
            'maximum_absolute':float(np.max(np.abs(x-y)))}


def load(folder):
    m=json.loads((folder/'shape.json').read_text());T,H,Q,B=map(m.get,['rows','kv_heads','query_heads','blocks'])
    q=bf_float((folder/'q.bin').read_bytes()).reshape(T,Q,256)
    cache=np.frombuffer((folder/'kv.bin').read_bytes(),dtype='u1').reshape(B,H,16,512)
    kv=FP8[cache.transpose(0,2,1,3).reshape(B*16,H,512)]
    return m,q,kv


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--chain',type=Path,required=True)
    ap.add_argument('--tree',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();report=[]
    for layer in sorted(a.tree.glob('layer-*')):
        mc,qc,kc=load(a.chain/layer.name);mt,qt,kt=load(layer)
        prefix=mc['context']-mc['rows'];assert prefix==mt['context']-mt['rows']
        report.append({'layer':layer.name,'prefix':prefix,'prefix_kv':difference(kc[:prefix],kt[:prefix]),
            'selected_query':difference(qc[:2],qt[:2]),'selected_kv':difference(kc[prefix:prefix+2],kt[prefix:prefix+2]),
            'primary_queries':difference(qc[:8],qt[:8])})
    assert report
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
