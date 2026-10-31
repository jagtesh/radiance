#!/usr/bin/env python3
"""Explicit scalar lowering of NVIDIA mma.m16n8k8 TF32; never a no-op replacement."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import re

# NVIDIA PTX ISA, Matrix Fragments for mma.m16n8k8 (TF32 A/B, FP32 C/D):
# https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-1688
OPCODE='mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32'
PATTERN=re.compile(re.escape(OPCODE)+r'\s+\{([^}]+)\}\s*,\s*\{([^}]+)\}\s*,\s*\{([^}]+)\}\s*,\s*\{([^}]+)\}\s*;')


def lower_one(match):
    vectors=[[s.strip() for s in part.split(',')] for part in match.groups()]
    d,a,b,c=vectors
    if list(map(len,vectors)) != [4,4,2,4]:raise ValueError('Unsupported TF32 fragment shape')
    if any(not re.fullmatch(r'%[A-Za-z0-9_$]+',r) for v in vectors for r in v):raise ValueError('Expected explicit register vectors')
    lines=['{ // MC AMD fallback: explicit TF32 operand bits, serial FP32 FMA; not native MMA rounding parity.',
           '.reg .b32 %mc_lane,%mc_group,%mc_tid,%mc_sa,%mc_sb0,%mc_sb1,%mc_a0,%mc_a1,%mc_b0,%mc_b1;',
           '.reg .f32 %mc_acc<4>; .reg .f32 %mc_fa0,%mc_fa1,%mc_fb0,%mc_fb1;',
           'mov.u32 %mc_lane, %laneid;', 'and.b32 %mc_group, %mc_lane, 28;',
           'and.b32 %mc_tid, %mc_lane, 3;', 'shl.b32 %mc_tid, %mc_tid, 3;']
    lines += [f'mov.f32 %mc_acc{i}, {c[i]};' for i in range(4)]
    for k in range(8):
        lines += [f'add.u32 %mc_sa, %mc_group, {k%4};',
                  f'add.u32 %mc_sb0, %mc_tid, {k%4};',f'add.u32 %mc_sb1, %mc_tid, {4+k%4};',
                  f'shfl.sync.idx.b32 %mc_a0, {a[2*(k//4)]}, %mc_sa, 31, -1;',
                  f'shfl.sync.idx.b32 %mc_a1, {a[2*(k//4)+1]}, %mc_sa, 31, -1;',
                  f'shfl.sync.idx.b32 %mc_b0, {b[k//4]}, %mc_sb0, 31, -1;',
                  f'shfl.sync.idx.b32 %mc_b1, {b[k//4]}, %mc_sb1, 31, -1;',
                  'mov.b32 %mc_fa0, %mc_a0;','mov.b32 %mc_fa1, %mc_a1;',
                  'mov.b32 %mc_fb0, %mc_b0;','mov.b32 %mc_fb1, %mc_b1;',
                  'fma.rn.f32 %mc_acc0, %mc_fa0, %mc_fb0, %mc_acc0;',
                  'fma.rn.f32 %mc_acc1, %mc_fa0, %mc_fb1, %mc_acc1;',
                  'fma.rn.f32 %mc_acc2, %mc_fa1, %mc_fb0, %mc_acc2;',
                  'fma.rn.f32 %mc_acc3, %mc_fa1, %mc_fb1, %mc_acc3;']
    # Delay writes until all A/B/C reads finish, including destination aliases.
    lines += [f'mov.f32 {d[i]}, %mc_acc{i};' for i in range(4)]
    return '\n'.join(lines+['}'])


def lower(text):
    if re.search(r'%mc_\w+', text):raise ValueError('Reserved scratch register namespace is already in use')
    # Predication of an MMA must be uniform for the original instruction too;
    # this transformer rejects it rather than predicating only a generated block.
    if re.search(r'@!?%\w+\s+'+re.escape(OPCODE),text):raise ValueError('Predicated MMA is not supported')
    result,count=PATTERN.subn(lower_one,text)
    if OPCODE in result:raise ValueError('Unrecognized TF32 MMA syntax remains')
    return result,count


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source',type=Path);ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();raw=args.source.read_bytes();text=(lzma.decompress(raw) if args.source.suffix=='.xz' else raw).decode()
    result,count=lower(text);args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'lowered.ptx').write_text(result)
    receipt={'source':str(args.source),'source_sha256':hashlib.sha256(raw).hexdigest(),
             'transformer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'lowered_sha256':hashlib.sha256(result.encode()).hexdigest(),'replaced_instructions':count,
             'instructions_changed':True,'kernel_executed':False,
             'scope':'Explicit warp fragment gather and FP32 arithmetic; no hardware-MMA bitwise rounding claim'}
    (args.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':main()
