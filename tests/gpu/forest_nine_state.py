#!/usr/bin/env python3
"""Nine-row native state/conv gates against the frozen eight-row serial plugin."""
import argparse
from array import array
import fcntl
import hashlib
import json
import math
from pathlib import Path
import struct
from native_abi import Driver, NativeOps
SHEAD = 16400

def ints(values):
    return array('i', values).tobytes()


def bf(values):
    out = array('H')
    for value in values:
        u, = struct.unpack('<I', struct.pack('<f', value))
        out.append((u + 0x7fff + ((u >> 16) & 1)) >> 16)
    return out.tobytes()


def wave(n, seed, amplitude):
    return (amplitude * math.sin((i + seed * 17) * .073) for i in range(n))


def fixture(parents, H, Hg, seed):
    lengths = [len(p) for p in parents]
    N, T, D = len(parents), sum(lengths), (2 * Hg + H) * 128
    state_head = array('f', wave(16384, seed + 11, .03))
    state_head.extend([-991.0] * (SHEAD - 16384))
    state = (state_head * (9 * N * H)).tobytes()
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    raw = [bf(wave(T * D, seed, 1.2)), bf(wave(D * 4, seed + 1, .4)),
           bf(wave(D, seed + 2, .1)), bf(wave(N * D * 10, seed + 3, .7)),
           ints(range(N)), bf(wave(T * H, seed + 4, .8)),
           bf(wave(T * H, seed + 5, 1.5)),
           array('f', (-2 + v for v in wave(H, seed + 6, .3))).tobytes(),
           array('f', wave(H, seed + 7, .1)).tobytes(), state,
           ints(s * 9 + t for s in range(N) for t in range(8)), ints([1] * N),
           ints(cu), bf(wave(T * H * 128, seed + 8, 1.1)),
           array('f', (1 + v for v in wave(128, seed + 9, .2))).tobytes(),
           b'\x91' * (T * H * 128 * 2), b'\x91' * (T * H * 128),
           b'\x91' * (T * H * 4), ints(p for row in parents for p in row),
           ints(s * 9 + 8 for s in range(N)), ints([0] * (N * Hg))]
    return raw, cu


def gather(data, rows, width):
    return b''.join(data[r * width:(r + 1) * width] for r in rows)


def path(parents, node):
    rows = []
    while node >= 0:
        rows.append(node)
        node = parents[node]
    return rows[::-1]


def serial_input(raw, seq, rows, H, Hg):
    D = (2 * Hg + H) * 128
    out = raw.copy()
    for field, width in ((0, D * 2), (5, H * 2), (6, H * 2), (13, H * 128 * 2)):
        out[field] = gather(raw[field], rows, width)
    out[3] = gather(raw[3], [seq], D * 10 * 2)
    out[4], out[10], out[11], out[12] = ints([0]), ints(range(8)), ints([1]), ints([0, len(rows)])
    anchor = gather(raw[9], [seq * 9 + 8], H * SHEAD * 4)
    out[9] = anchor * 9
    out[15], out[16], out[17] = b'\x91' * (len(rows) * H * 128 * 2), b'\x91' * (len(rows) * H * 128), b'\x91' * (len(rows) * H * 4)
    out[18], out[19], out[20] = ints([-1] + list(range(len(rows) - 1))), ints([0]), ints([0] * Hg)
    return out

def native_fixture(parents, H, Hg, seed):
    raw, cu = fixture(parents, H, Hg, seed)
    W = H*SHEAD*4
    raw[9] = gather(raw[9], [8], W) + bytes(W)
    raw[10] = ints([0]*3+[1]*3+[-1]*2)
    return raw


def resize_conv(raw, H, Hg, entries):
    out = raw.copy(); D=(2*Hg+H)*128; old=len(raw[3])//(D*2)
    out[3]=b''.join(raw[3][ch*old*2:ch*old*2+min(old,entries)*2]+
                   b'\x91'*(max(0,entries-old)*2) for ch in range(D))
    return out


def invoke(ops, raw, H, Hg, tree=False, pack=False):
    D=(2*Hg+H)*128; T=len(raw[18])//4; C=len(raw[3])//(D*2)
    state=(9,1,[2,H,128,128],[H*SHEAD,SHEAD,128,1])
    conv=(3,3,[1,D,C]);si=(10,11,[1,8]);ci=(4,11,[1]);cu=(12,11,[2]);parents=(18,11,[T])
    if pack:
        return ops.call(raw,[state,conv,si,ci,cu,parents,(21,11,[1])],
                        'r4d_rad_forest_state_pack',{'q_len':T},writable=(3,9))
    specs=[(0,3,[T,D]),(1,3,[D,4]),(2,3,[D]),conv,ci,
           (5,3,[T,H]),(6,3,[T,H]),(7,1,[H]),(8,1,[H]),state,si,
           (11,11,[1]),cu,(13,3,[T,H*128]),(14,1,[128]),
           (15,3,[T,H,128]),(16,4,[T,H,128]),(17,1,[T,H])]
    if tree: specs.append(parents)
    return ops.call(raw,specs,'r4d_rad_gdn_tree_update' if tree else 'r4d_rad_gdn_conv_recurrent_update',
        {'q_len':T,'head_k':128,'head_v':128,'conv_width':4,'n_head_v':H,
         'scale':1/(128**.5),'eps':1e-6,'act':'silu','state_form':'anchor'},writable=(3,9,15,16,17,20))


def check(current, stock, H, Hg, fork, accepted):
    W=H*SHEAD*4; D=(2*Hg+H)*128; ps=[-1,0,1,2,3,4,5,6,fork]
    prior=native_fixture([[-1,0,1,2,3,4,5,6]],H,Hg,101)
    ref_prior=invoke(stock,prior,H,Hg)
    wide_prior=invoke(current,resize_conv(prior,H,Hg,11),H,Hg)
    assert resize_conv(wide_prior,H,Hg,10)==ref_prior, 'linear changed with wider storage'
    raw=native_fixture([ps],H,Hg,7)
    raw[3],raw[9],raw[11]=ref_prior[3],ref_prior[9],ints([accepted])
    wide=resize_conv(raw,H,Hg,11); actual=invoke(current,wide,H,Hg,tree=True)
    for leaf in range(9):
        local=path(ps,leaf);sr=serial_input(raw,0,local,H,Hg)
        sr[9],sr[10],sr[11]=raw[9],raw[10],raw[11]
        ref=invoke(stock,sr,H,Hg)
        assert actual[9][:W]==ref[9][:W], 'anchor'
        for field,width in ((15,H*128*2),(16,H*128),(17,H*4)):
            assert gather(actual[field],[leaf],width)==gather(ref[field],[len(local)-1],width), ('node',leaf,field)
        packed=invoke(current,actual+[ints([leaf])],H,Hg,pack=True)
        for head in range(H):
            off=(H+head)*SHEAD*4; end=off+len(local)*648*4
            assert packed[9][off:end]==ref[9][off:end], ('factors',leaf)
            assert packed[9][end:off+SHEAD*4]==actual[9][end:off+SHEAD*4], 'factor tail'
        for ch in range(D):
            assert packed[3][ch*22:ch*22+(len(local)+2)*2]==ref[3][ch*20:ch*20+(len(local)+2)*2], ('conv',leaf)
        fresh=resize_conv(native_fixture([[-1,0,0]],H,Hg,31+leaf),H,Hg,11)
        fresh[9],fresh[3],fresh[11]=packed[9],packed[3],ints([len(local)])
        expected=fresh.copy();expected[9]=ref[9];expected[3]=resize_conv(ref,H,Hg,11)[3]
        got=invoke(current,fresh,H,Hg,tree=True);want=invoke(current,expected,H,Hg,tree=True)
        assert got[9][:W]==want[9][:W], 'warm anchor'
        for f in (15,16,17):assert got[f]==want[f], ('warm output',leaf,f)
        for head in range(H):
            off=(H+head)*SHEAD*4
            assert got[9][off:off+3*648*4]==want[9][off:off+3*648*4], 'warm factors'
        for ch in range(D):assert got[3][ch*22:ch*22+10]==want[3][ch*22:ch*22+10], 'warm conv'
    return {'heads':H,'fork':fork,'previous_accept':accepted,'nodes':9,'exact':True}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plugin',type=Path,required=True)
    ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'checks':[]};d=None
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
            current=NativeOps(d,a.plugin.resolve());stock=NativeOps(d,a.reference.resolve())
            for H,Hg,fork,accepted in [(6,2,0,1),(6,2,2,4),(48,16,4,8)]:
                report['checks'].append(check(current,stock,H,Hg,fork,accepted))
            report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.plugin,a.reference,Path(__file__),Path(__file__).with_name('native_abi.py')]}
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['checks']))
if __name__=='__main__':main()
