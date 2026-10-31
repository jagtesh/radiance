#!/usr/bin/env python3
"""Sixteen-row compact GDN against serial one-token pre-change GPU evaluation.

An isolated component gate; production still compiles the eight-row bound.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tree_gdn_probe import Probe, fixture, gather, ints, path, SHEAD


def compact_input(raw, H, Hg):
    raw=raw.copy();D=(2*Hg+H)*128
    raw[9]=gather(raw[9],[8],H*SHEAD*4)
    raw[3]=b''.join(raw[3][ch*20:(ch+1)*20]+bytes(16) for ch in range(D))
    raw[10]=ints(range(16));raw[19]=ints([0])
    return raw


def check(probe, parents, H, Hg, seed):
    raw,_=fixture([parents],H,Hg,seed)
    compact=compact_input(raw,H,Hg)
    tree=probe.invoke(compact,H,Hg,1,1)
    D=(2*Hg+H)*128;state_width=H*SHEAD*4
    anchor=compact[9]
    history=b''.join(raw[3][ch*20:ch*20+6] for ch in range(D))
    assert tree[9]==anchor
    one,_=fixture([[-1]],H,Hg,seed)
    def serial_token(node, state, conv, source):
        r=one.copy()
        for field,width in ((0,D*2),(5,H*2),(6,H*2),(13,H*128*2)):
            r[field]=gather(source[field],[node],width)
        r[9]=state*9
        r[3]=b''.join(conv[ch*6:(ch+1)*6]+bytes(14) for ch in range(D))
        result=probe.invoke(r,H,Hg,1,0,stock=True)
        return gather(result[9],[0],state_width),b''.join(result[3][ch*20:ch*20+6] for ch in range(D)),result
    for selected in range(-1,len(parents)):
        state,conv=anchor,history
        for node in path(parents,selected):
            state,conv,reference=serial_token(node,state,conv,raw)
        if selected>=0:
            for field,width in ((15,H*128*2),(16,H*128),(17,H*4)):
                assert gather(tree[field],[selected],width)==reference[field],(seed,parents,selected,field)
        commit=[tree[9],compact[10],compact[19],raw[0],compact[3],raw[12],raw[18],ints([selected]),
                b'\x91'*state_width,b'\x91'*(D*6),tree[21]]
        result=probe.invoke(commit,H,Hg,1,0,commit=True)
        assert result[8]==state and result[9]==conv,(seed,selected,'commit')
        # A new compact round starts from only the selected state/history.
        fresh,_=fixture([[-1]],H,Hg,seed+1000+selected)
        for field in (1,2,7,8,14):fresh[field]=raw[field]
        expected_state,expected_conv,expected=serial_token(0,state,conv,fresh)
        carry=compact_input(fresh,H,Hg);carry[9]=state
        carry[3]=b''.join(conv[ch*6:(ch+1)*6]+bytes(30) for ch in range(D))
        next_tree=probe.invoke(carry,H,Hg,1,1)
        for field in (15,16,17):assert next_tree[field]==expected[field],(seed,selected,'continuation',field)
        commit=[next_tree[9],carry[10],carry[19],carry[0],carry[3],carry[12],carry[18],ints([0]),
                b'\x91'*state_width,b'\x91'*(D*6),next_tree[21]]
        result=probe.invoke(commit,H,Hg,1,0,commit=True)
        assert result[8]==expected_state and result[9]==expected_conv,(seed,selected,'continuation commit')
    return {'parents':parents,'heads':H,'key_heads':Hg,'seed':seed,'nodes':len(parents),
            'commits':len(parents)+1,'warm_continuations':len(parents)+1,'exact':True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--stock',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    files=[args.plugin,args.stock,Path(__file__),Path(__file__).with_name('tree_gdn_probe.py'),
           Path(__file__).with_name('tree_gdn_probe.hip'),
           Path(__file__).resolve().parents[3]/'libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip']
    report={'passed':False,'scope':__doc__,'checks':[],
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    probe=Probe(args.plugin.resolve(),args.stock.resolve(),True)
    report['device']=probe.d.name
    try:
        topologies=[[-1]+list(range(15)),[-1]+list(range(14))+[6],
                    [-1]+[(i-1)//2 for i in range(1,16)]]
        for H,Hg in ((6,2),(48,16)):
            for seed in (17,93):
                for parents in topologies:report['checks'].append(check(probe,parents,H,Hg,seed))
        report['passed']=True
    finally:
        probe.d.close();(args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'fixtures':len(report['checks']),
                      'nodes':sum(c['nodes'] for c in report['checks']),
                      'commits':sum(c['commits'] for c in report['checks'])}))


if __name__=='__main__':main()
