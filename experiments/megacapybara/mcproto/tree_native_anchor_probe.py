#!/usr/bin/env python3
"""Native ANC tree verification, selected-factor commit and warm continuation."""
import argparse
import ctypes as c
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from tree_gdn_probe import Probe, fixture, gather, ints, path, serial_input, SHEAD


class NativeProbe(Probe):
    def invoke_native(self, raw, H, Hg, N, mode, stock=False):
        first = len(self.d.allocations)
        try:
            pointers = [self.d.allocate(v) for v in raw]
            args = (c.c_uint64 * len(pointers))(*(p.value for p in pointers))
            lib = self.stock if stock else self.tree
            if mode == 5:
                fn = lib.mc_tree_native_pack
                fn.argtypes = [c.POINTER(c.c_uint64)] + [c.c_int]*3 + [c.c_void_p]
                fn.restype = c.c_int
                rc = fn(args, N, H, Hg, None)
                writable = (3, 9)
            else:
                rc = lib.mc_tree_gdn_launch(args, N, H, Hg, mode, None)
                writable = (3, 9, 15, 16, 17, 20)
            if rc:
                raise RuntimeError(f'native launch returned {rc}')
            self.d.call('cuCtxSynchronize')
            result = [self.d.read_checked(p) for p in pointers]
            for i, (a, b) in enumerate(zip(raw, result)):
                if i not in writable:
                    assert a == b, f'input mutation {i}'
            return result
        finally:
            while len(self.d.allocations) > first:
                p, _, _ = self.d.allocations.pop()
                self.d.call('cuMemFree_v2', p)


class NativeABIProbe(NativeProbe):
    def __init__(self, tree, stock, plugin):
        super().__init__(tree,stock)
        from native_abi import NativeOps
        self.ops=NativeOps(self.d,plugin)

    def invoke_native(self,raw,H,Hg,N,mode,stock=False):
        if stock: return super().invoke_native(raw,H,Hg,N,mode,stock=True)
        D=(2*Hg+H)*128;T=len(raw[18])//4
        state=(9,1,[2*N,H,128,128],[H*SHEAD,SHEAD,128,1])
        conv=(3,3,[N,D,10]);si=(10,11,[N,8]);ci=(4,11,[N]);cu=(12,11,[N+1])
        parents=(18,11,[T]);selected=(21,11,[N])
        if mode==5:
            return self.ops.call(raw,[state,conv,si,ci,cu,parents,selected],
                'r4d_rad_forest_state_pack',{'q_len':8},writable=(3,9))
        specs=[(0,3,[T,D]),(1,3,[D,4]),(2,3,[D]),conv,ci,
               (5,3,[T,H]),(6,3,[T,H]),(7,1,[H]),(8,1,[H]),state,si,
               (11,11,[N]),cu,(13,3,[T,H*128]),(14,1,[128]),
               (15,3,[T,H,128]),(16,4,[T,H,128]),(17,1,[T,H])]
        if mode==3:specs.append(parents)
        return self.ops.call(raw,specs,'r4d_rad_gdn_tree_update' if mode==3 else
            'r4d_rad_gdn_conv_recurrent_update',
            {'q_len':8,'head_k':128,'head_v':128,'conv_width':4,'n_head_v':H,
             'scale':1/(128**.5),'eps':1e-6,'act':'silu','state_form':'anchor'},
            writable=(3,9,15,16,17,20))


def native_fixture(parents, H, Hg, seed):
    raw, cu = fixture(parents, H, Hg, seed)
    W = H*SHEAD*4
    raw[9] = b''.join(gather(raw[9], [s*9+8], W) + bytes(W) for s in range(len(parents)))
    raw[10] = ints(i for s in range(len(parents)) for i in [s*2]*3 + [s*2+1]*3 + [-1]*2)
    raw[19] = ints([-1]*len(parents))  # Native ANC must not use prototype root slots.
    return raw, cu


def check(probe, parents, H, Hg, seed, previous_accept):
    N, W, D = len(parents), H*SHEAD*4, (2*Hg+H)*128
    prior, _ = native_fixture([[-1,0,1,2,3,4,5,6]]*N, H, Hg, seed+100)
    prior_ref = probe.invoke_native(prior, H, Hg, N, 4, stock=True)
    assert probe.invoke_native(prior, H, Hg, N, 4) == prior_ref, 'native linear changed'
    raw, cu = native_fixture(parents, H, Hg, seed)
    raw[3], raw[9], raw[11] = prior_ref[3], prior_ref[9], ints([previous_accept]*N)
    tree = probe.invoke_native(raw, H, Hg, N, 3)
    nodes = 0
    for seq, ps in enumerate(parents):
        for leaf in range(len(ps)):
            local = path(ps, leaf)
            sr = serial_input(raw, seq, [cu[seq]+p for p in local], H, Hg)
            sr[9] = gather(raw[9], [seq*2, seq*2+1], W)
            sr[10], sr[11] = ints([0]*3+[1]*3+[-1]*2), ints([previous_accept])
            ref = probe.invoke_native(sr, H, Hg, 1, 4, stock=True)
            assert probe.invoke_native(sr, H, Hg, 1, 4) == ref, 'serial anchor parity'
            assert gather(tree[9], [seq*2], W) == ref[9][:W], 'advanced anchor mismatch'
            for field, width in ((15,H*128*2),(16,H*128),(17,H*4)):
                assert gather(tree[field], [cu[seq]+leaf], width) == gather(ref[field], [len(local)-1], width), (seq,leaf,field)
            pack = tree + [ints([leaf if s == seq else 0 for s in range(N)])]
            packed = probe.invoke_native(pack, H, Hg, N, 5)
            assert gather(packed[9], [seq*2], W) == ref[9][:W], 'pack changed anchor'
            for head in range(H):
                got = ((seq*2+1)*H+head)*SHEAD*4
                want = (H+head)*SHEAD*4
                assert packed[9][got:got+len(local)*648*4] == ref[9][want:want+len(local)*648*4], 'selected factors'
                # Marker and unused state storage must not be touched by packing.
                end = got+len(local)*648*4
                assert packed[9][end:got+SHEAD*4] == tree[9][end:got+SHEAD*4], 'factor tail changed'
            for ch in range(D):
                a = (seq*D+ch)*20
                assert packed[3][a:a+(len(local)+2)*2] == ref[3][ch*20:ch*20+(len(local)+2)*2], 'selected convolution'
            fresh, _ = native_fixture([[-1,0,0]], H, Hg, seed+200+leaf)
            fresh[9] = gather(packed[9], [seq*2,seq*2+1], W)
            fresh[3] = gather(packed[3], [seq], D*20)
            fresh[11] = ints([len(local)])
            expected = fresh.copy(); expected[9], expected[3] = ref[9], ref[3]
            # Rejected tail bytes deliberately differ. Compare all live outputs,
            # advanced anchor and the next round's factors/history, not dead scratch.
            got_next = probe.invoke_native(fresh,H,Hg,1,3)
            want_next = probe.invoke_native(expected,H,Hg,1,3)
            for field in (15,16,17,20):
                assert got_next[field] == want_next[field], ('warm output',field)
            assert got_next[9][:W] == want_next[9][:W], 'warm advanced anchor'
            for head in range(H):
                start=(H+head)*SHEAD*4
                assert got_next[9][start:start+3*648*4] == want_next[9][start:start+3*648*4], 'warm factors'
            for ch in range(D):
                assert got_next[3][ch*20:ch*20+10] == want_next[3][ch*20:ch*20+10], 'warm history'
            nodes += 1
    return {'parents':parents,'heads':H,'key_heads':Hg,'seed':seed,'previous_accepted':previous_accept,
            'nodes':nodes,'selected_commits':nodes,'warm_branch_continuations':nodes,'exact':True}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--native-plugin',type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'scope':'Native ANC recurrent/conv integration only; not whole-model forest serving.','checks':[]}
    probe=None
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            ctor=NativeABIProbe if args.native_plugin else NativeProbe
            extra=[args.native_plugin.resolve()] if args.native_plugin else []
            probe=ctor(args.build_dir.resolve()/'tree.so',args.build_dir.resolve()/'stock.so',*extra)
            for H,Hg in [(1,1),(6,2),(48,16)]:
                for ps in [[[-1,0,1,2,3,4,5,5]],[[-1,0,0,0,0,0,0,0]],
                           [[-1,0,1,0,3,2,5,4],[-1,0,1]]]:
                    for accepted in [1,4,8]:
                        report['checks'].append(check(probe,ps,H,Hg,17,accepted))
            bad=0
            for parents in [[0],[-1,-1],[-1,2],[-1,-2]]:
                raw,_=native_fixture([parents],6,2,99)
                assert probe.invoke_native(raw,6,2,1,3)==raw,'invalid tree wrote state'
                bad+=1
            raw,_=native_fixture([[-1,0,0]],6,2,99)
            for leaf in [-2,-1,3]:
                packet=raw+[ints([leaf])]
                assert probe.invoke_native(packet,6,2,1,5)==packet,'invalid commit wrote state'
                bad+=1
            report['invalid_cases']=bad
            report['passed']=True
    except BaseException as exc:
        report['error']=repr(exc)
        raise
    finally:
        if probe: probe.d.close()
        files=[Path(__file__),args.build_dir/'tree.so',args.build_dir/'stock.so',
               Path('libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip'),
               Path('libr4d/r4d_forest_state.h'),Path('experiments/megacapybara/mcproto/tree_gdn_probe.hip')]
        if args.native_plugin: files.append(args.native_plugin)
        report['native_plugin_abi']=29 if args.native_plugin else None
        report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}
        snapshots=args.out/'sources';snapshots.mkdir()
        for p in files:
            if p.exists() and p.suffix!='.so': shutil.copy2(p,snapshots/p.name)
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'fixtures':len(report['checks']),
                      'nodes':sum(x['nodes'] for x in report['checks'])}))

if __name__=='__main__':main()
