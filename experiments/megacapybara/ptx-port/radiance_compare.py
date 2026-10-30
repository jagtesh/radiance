#!/usr/bin/env python3
"""Catalogue-selected Radiance vs translated MC kernels; serialized microbench."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import time

from driver_probe import Driver,f32,fixture,reference
from isolate import SYMBOL,WALK_SYMBOL
from walk_probe import law


def rad_uniform(seed,base,round_):
    mask=(1<<64)-1
    key=0x4d5450434f55504c+round_
    z=((seed^key)*0x9e3779b97f4a7c15+base+0x9e3779b97f4a7c15)&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    z^=z>>31
    return (z>>11)*2**-53


def make_case(d,adapter,walk_fn,pair_fn,sequences,seed,sampled,mc_mode=False,hip_walk=None,hip_pairs=None,
              sample_temperature=1.0,sample_top_p=1.0):
    # Archived ABI-27 adapters retain FP64 Q/temperature; rebuilt ABI-28 uses FP32
    # at source. Query the adapter, never interpret an old binary with a new wire.
    state_bytes=adapter.radbench_state_bytes() if hasattr(adapter,'radbench_state_bytes') else 248
    assert state_bytes in (184,248),'unknown DFlash wire'
    fp32_wire=state_bytes==184
    fp32_features=hasattr(adapter,'radbench_feature_bytes') and adapter.radbench_feature_bytes()==4
    buffers=fixture(sequences,seed,'signed')
    base,ids,features,pred,succ,_,anchors,edges=buffers
    # Both routes see exactly the same numeric features. Archived adapters use
    # BF16-rounded inputs; current adapters preserve FP32. Radiance omits the
    # unused anchor feature row in either layout.
    hp=array('f' if fp32_features else 'H')
    for seq in range(sequences):
        for pos in range(8):
            for j in range(256):
                at=seq*2048+pos*256+j
                bits=struct.unpack('<I',struct.pack('<f',features[at]))[0]>>16
                if not fp32_features: features[at]=struct.unpack('<f',struct.pack('<I',bits<<16))[0]
                if pos: hp.append(features[at] if fp32_features else bits)
    mapping=array('i',range(257))
    buffers[5]=mapping
    oracle=reference(buffers,exact=True)
    inputs=[base,ids,features,pred,succ,mapping,anchors]
    shared=[d.allocate(v.tobytes()) for v in inputs]
    temperature=f32(sample_temperature) if sampled else 0.0
    top_p=f32(sample_top_p)
    assert mc_mode or (temperature in (0.0,1.0) and top_p==1.0),'custom settings require the reconstructed-law oracle'
    def mc_key(seq):
        return (seed+seq)^((17*0x9e3779b97f4a7c15)&((1<<64)-1)) if mc_mode else seed+seq
    cfg=b''.join(struct.pack('<ffQII',temperature,top_p,mc_key(seq),0,0xdeadbeef) for seq in range(sequences))
    path=array('i',[-999]*(sequences*8))
    q=array('f',[-999.0]*(sequences*112))
    mapped=array('i',[-999]*(sequences*112))
    mass=array('f',[-999.0]*(sequences*7))
    mc=shared+[d.allocate(cfg),d.allocate(path.tobytes()),d.allocate(q.tobytes()),
               d.allocate(mapped.tobytes()),d.allocate(mass.tobytes())]
    mc_no_mass=mc[:11]+[c.c_uint64(0)]
    pair=shared+[d.allocate(edges.tobytes())]
    rad_anchor=array('i',[-999]*(sequences*8))
    for seq in range(sequences): rad_anchor[seq*8]=anchors[seq]
    draws=b''.join(struct.pack('<QQQiIff',seed+seq,17,100+seq,seq,int(sampled),temperature,top_p)
                   if fp32_wire else struct.pack('<QQQiId',seed+seq,17,100+seq,seq,int(sampled),temperature)
                   for seq in range(sequences))
    rad=[shared[1],shared[0],d.allocate(hp.tobytes()),d.allocate(rad_anchor.tobytes()),
         shared[3],shared[4],d.allocate(path.tobytes()),d.allocate(draws),d.allocate(bytes(sequences*7*state_bytes))]
    pointers=(c.c_uint64*9)(*(p.value for p in rad))
    def launch_rad(stream):
        rc=adapter.radbench_launch(pointers,sequences,stream)
        if rc: raise RuntimeError(f'production RadLaunch returned {rc}')
    routes={
        'megacapybara_walk_with_mass':lambda stream:d.launch(walk_fn,mc,(sequences,1,1),stream=stream),
        'megacapybara_walk_no_mass':lambda stream:d.launch(walk_fn,mc_no_mass,(sequences,1,1),stream=stream),
        'radiance_coupled_selector':launch_rad,
        'megacapybara_pairs':lambda stream:d.launch(pair_fn,pair,(7,16,sequences),stream=stream),
    }
    # Verify the original production kernel, not a recompiled approximation.
    launch_rad(None)
    d.call('cuCtxSynchronize')
    actual=array('i'); actual.frombytes(d.read_checked(rad[6]))
    states=d.read_checked(rad[8])
    max_q_error=0.0
    for seq in range(sequences):
        previous=0
        for pos in range(7):
            scores=oracle[seq*1792+pos*256+previous*16:seq*1792+pos*256+previous*16+16]
            best=max(range(16),key=lambda k:scores[k])
            if sampled:
                if mc_mode:
                    key=(seed+seq)^((17*0x9e3779b97f4a7c15)&((1<<64)-1))
                    picked,probabilities=law(scores,temperature,top_p,key,pos+1)
                else:
                    scores=[f32(x-scores[best]) for x in scores]
                    weights=[f32(2**f32(x*f32(math.log2(math.e)))) if fp32_wire else math.exp(x) for x in scores]
                    total=0.0
                    for weight in weights: total=f32(total+weight) if fp32_wire else total+weight
                    probabilities=[f32(w/total) if fp32_wire else w/total for w in weights]
                    qsum=0.0
                    for probability in probabilities: qsum=f32(qsum+probability) if fp32_wire else qsum+probability
                    uniform=rad_uniform(seed+seq,17,pos+1)
                    u=f32(f32(uniform)*qsum) if fp32_wire else uniform*qsum
                    picked=15
                    for k,probability in enumerate(probabilities):
                        u=f32(u-probability) if fp32_wire else u-probability
                        if u<0: picked=k; break
            else: picked=best
            expected=ids[seq*112+pos*16+picked]
            assert actual[seq*8+pos]==expected,('Radiance CPU path mismatch',seq,pos,actual[seq*8+pos],expected)
            offset=(pos*sequences+seq)*state_bytes
            status,round_,x,count=struct.unpack_from('<4i',states,offset+40)
            assert (status in (1,2) if sampled and mc_mode else status==int(sampled)),('Radiance state status mismatch',status)
            assert (round_,x)==(pos+1,expected),'Radiance state header mismatch'
            assert states[offset:offset+32]==draws[seq*40:seq*40+32],'Radiance draw binding mismatch'
            if sampled:
                assert 1<=count<=16,('invalid support count',count)
                stored_ids=struct.unpack_from('<16i',states,offset+56)
                stored_q=struct.unpack_from('<16f' if fp32_wire else '<16d',states,offset+120)
                assert len(set(stored_ids[:count]))==count,'duplicate support'
                expected_ids=ids[seq*112+pos*16:seq*112+pos*16+16]
                observed={stored_ids[j]:stored_q[j] for j in range(count)}
                assert all(token in expected_ids and value>0 for token,value in observed.items())
                assert all(x==-1 for x in stored_ids[count:]) and all(x==0 for x in stored_q[count:]),'uncleared tail'
                # Device exp2 may flush subnormals. A missing normal probability
                # remains an error; do not relax support checks to the Q tolerance.
                for k,token in enumerate(expected_ids):
                    if token not in observed:
                        assert probabilities[k]<(2**-126 if fp32_wire else 2**-1022),('dropped normal mass',seq,pos,k,probabilities[k])
                error=max(abs(observed.get(token,0)-probabilities[k]) for k,token in enumerate(expected_ids))
                assert error<(3e-6 if mc_mode or fp32_wire else 1e-12),('Radiance Q mismatch',error)
                max_q_error=max(error,max_q_error)
            previous=picked
        assert actual[seq*8+7]==-999,'Radiance reserved path slot changed'
    # Independently verify MC on the same matched input, using MC's own RNG.
    routes['megacapybara_walk_with_mass'](None)
    d.call('cuCtxSynchronize')
    mc_actual=array('i'); mc_actual.frombytes(d.read_checked(mc[8]))
    mc_q=array('f'); mc_q.frombytes(d.read_checked(mc[9]))
    for seq in range(sequences):
        previous=0
        for pos in range(7):
            scores=oracle[seq*1792+pos*256+previous*16:seq*1792+pos*256+previous*16+16]
            picked,probabilities=law(scores,temperature,top_p,mc_key(seq),pos+1)
            assert mc_actual[seq*8+pos]==ids[seq*112+pos*16+picked],'MC path mismatch'
            observed=mc_q[seq*112+pos*16:seq*112+pos*16+16]
            assert max(abs(x-y) for x,y in zip(observed,probabilities))<3e-6,'MC Q mismatch'
            previous=picked
        assert mc_actual[seq*8+7]==-999,'MC reserved path slot changed'
    if not sampled or mc_mode: assert actual==mc_actual,'cross-implementation path mismatch'
    routes['megacapybara_pairs'](None)
    d.call('cuCtxSynchronize')
    assert d.read_checked(pair[7])==oracle.tobytes(),'MC pair oracle mismatch'
    if hip_walk:
        raw_pointers=(c.c_uint64*12)(*(p.value for p in mc))
        def launch_hip_walk(stream):
            rc=hip_walk.mc_walk_launch(raw_pointers,sequences,stream)
            if rc: raise RuntimeError(f'HIP reconstruction walk returned {rc}')
        original_path=d.read_checked(mc[8]);original_q=d.read_checked(mc[9]);original_ids=d.read_checked(mc[10])
        launch_hip_walk(None);d.call('cuCtxSynchronize')
        assert d.read_checked(mc[8])==original_path,'HIP reconstruction path mismatch'
        assert d.read_checked(mc[10])==original_ids,'HIP reconstruction mapping mismatch'
        got=array('f');got.frombytes(d.read_checked(mc[9]))
        want=array('f');want.frombytes(original_q)
        assert max(abs(x-y) for x,y in zip(got,want))<3e-6,'HIP reconstruction Q mismatch'
        routes['hip_reconstruction_walk']=launch_hip_walk
    if hip_pairs:
        raw_pair=(c.c_uint64*8)(*(p.value for p in pair))
        def launch_hip_pairs(stream):
            rc=hip_pairs.mc_pairs_launch(raw_pair,sequences,stream)
            if rc: raise RuntimeError(f'HIP reconstruction pairs returned {rc}')
        launch_hip_pairs(None);d.call('cuCtxSynchronize')
        assert d.read_checked(pair[7])==oracle.tobytes(),'HIP reconstruction pair oracle mismatch'
        routes['hip_reconstruction_pairs']=launch_hip_pairs
    # Every input and all allocation guards checked after validation and timing.
    frozen={p.value:raw for p,raw in zip(shared,[v.tobytes() for v in inputs])}
    frozen.update({rad[2].value:hp.tobytes(),rad[3].value:rad_anchor.tobytes(),
                   rad[7].value:draws,mc[7].value:cfg})
    def final_checks():
        for pointer,size,_ in d.allocations:
            raw=d.read_checked(c.c_uint64(pointer+256))
            if pointer+256 in frozen: assert raw==frozen[pointer+256],'timing changed input'
    return routes,{'sequences':sequences,'seed':seed,'sampled':sampled,'temperature':temperature,
                   'top_p':top_p,'steps':7,'top_k':16,'rank':256,'vocab_rows':257,
                   'matched_numeric_features':True,'radiance_state_bytes':state_bytes,
                   'radiance_q_dtype':'float32' if fp32_wire else 'float64',
                   'radiance_feature_dtype':'float32' if fp32_features else 'bfloat16',
                   'radiance_max_q_oracle_error':max_q_error,
                   'radiance_cpu_path_and_state_passed':True,'mc_cpu_path_and_q_passed':True,
                   'greedy_paths_identical':not sampled},final_checks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--adapter',required=True,type=Path)
    ap.add_argument('--pairs',required=True,type=Path)
    ap.add_argument('--walk',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--reverse-cases',action='store_true')
    ap.add_argument('--mc-mode',action='store_true',help='Validate the MC-derived prototype law, not the legacy Radiance RNG')
    ap.add_argument('--hip-walk',type=Path)
    ap.add_argument('--hip-pairs',type=Path)
    ap.add_argument('--sampled-only',action='store_true')
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report={'passed':False,'cases':[],'plugin':str(a.plugin),'plugin_sha256_before':digest(a.plugin),
            'adapter_sha256':digest(a.adapter),'pairs_sha256':digest(a.pairs),'walk_sha256':digest(a.walk),
            'radiance_route':None,'mc_prototype_mode':a.mc_mode,
            'pairs_radiance_equivalent':None,
            'pairs_note':'No standalone all-pairs lattice operation in current production DFlash2; fused selector computes only its selected predecessor path.'}
    d=None
    try:
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['device']=d.name
        adapter=c.CDLL(str(a.adapter.resolve()))
        adapter.radbench_load.argtypes=[c.c_char_p]; adapter.radbench_load.restype=c.c_int
        adapter.radbench_error.restype=c.c_char_p
        adapter.radbench_launch.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_void_p]
        adapter.radbench_launch.restype=c.c_int
        if adapter.radbench_load(str(a.plugin.resolve()).encode()): raise RuntimeError(adapter.radbench_error().decode())
        if hasattr(adapter,'radbench_select_name'):
            adapter.radbench_select_name.restype=c.c_char_p
            report['radiance_route']=adapter.radbench_select_name().decode()
        else: report['radiance_route']='production dflash_select_coupled_bf16 (archived adapter)'
        if a.mc_mode:
            source_root=Path(__file__).resolve().parent.parent/'mcproto'
            report['prototype_sources_sha256']={str(p):digest(p) for p in sorted(source_root.iterdir()) if p.suffix in ('.hip','.cpp','.h')}
        def load_hip(path,symbol):
            if path is None:return None
            lib=c.CDLL(str(path.resolve()));launch=getattr(lib,symbol)
            launch.argtypes=[c.POINTER(c.c_uint64),c.c_uint,c.c_void_p];launch.restype=c.c_int
            report[symbol+'_sha256']=digest(path)
            return lib
        hip_walk=load_hip(a.hip_walk,'mc_walk_launch')
        hip_pairs=load_hip(a.hip_pairs,'mc_pairs_launch')
        pair_fn,_=d.module(a.pairs.read_bytes(),SYMBOL)
        walk_fn,_=d.module(a.walk.read_bytes(),WALK_SYMBOL)
        specs=[(1,2,False),(3,3,False),(1,2,True)]
        if a.sampled_only:specs=[(1,2,True)]
        if a.reverse_cases: specs.reverse()
        for sequences,seed,sampled in specs:
            routes,case,final_checks=make_case(d,adapter,walk_fn,pair_fn,sequences,seed,sampled,a.mc_mode,hip_walk,hip_pairs)
            case['measurements']=[]
            names=['megacapybara_walk_with_mass','radiance_coupled_selector',
                   'megacapybara_walk_no_mass','megacapybara_pairs']
            names += [name for name in ('hip_reconstruction_walk','hip_reconstruction_pairs') if name in routes]
            # ABBA / BAAB ordering: each implementation appears first and last.
            order=names+list(reversed(names))+list(reversed(names))+names
            for name in order:
                timing=d.benchmark(routes[name],nodes=128,repeats=8,batches=11)
                case['measurements'].append({'route':name,**timing})
            case['summary']={}
            for name in names:
                windows=[row for row in case['measurements'] if row['route']==name]
                medians=[row['median_us'] for row in windows]
                case['summary'][name]={'median_of_window_medians_us':statistics.median(medians),
                                      'window_medians_us':medians,
                                      'min_window_median_us':min(medians),'max_window_median_us':max(medians)}
            final_checks()
            case['guards_and_inputs_after_timing_passed']=True
            report['cases'].append(case)
            print(json.dumps({'sequences':sequences,'sampled':sampled,'summary':case['summary']}),flush=True)
        report['plugin_sha256_after']=digest(a.plugin)
        assert report['plugin_sha256_before']==report['plugin_sha256_after'],'production binary changed'
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error)
        raise
    finally:
        if d is not None:
            try:d.close()
            except Exception as error:report['cleanup_error']=repr(error)
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'passed':report['passed'],'cases':len(report['cases'])}),flush=True)


if __name__=='__main__':main()
