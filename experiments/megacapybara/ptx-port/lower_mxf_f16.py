#!/usr/bin/env python3
"""Experimental MXF reconstruction using two supported FP16 matrix operations.

FP4/FP6/FP8 operand codes are exactly representable as FP16. Repack original
fragments with warp gathers, accumulate an unscaled32-K dot, then apply the
per-block power-of-two scales. Rounding may differ from scalar or NVIDIA MXF
accumulation; independent whole-kernel tests are required. Extreme/nonfinite
scales use the existing scalar reconstruction instead. Not a native payload.
"""
import re
from lower_mxf import PATTERN,PREFIX,TYPES,decode,scale,lower_one as scalar_one

F16='mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32'


def one(match,index):
    at,bt,ds,aa,bb,cs,sa,ba,ta,sb,bs,tb=match.groups()
    if at not in TYPES or bt not in TYPES:raise ValueError('Unsupported operand format')
    d,a,b,c=([r.strip() for r in item.split(',')] for item in (ds,aa,bb,cs))
    if list(map(len,(d,a,b,c)))!=[4,4,2,4]:raise ValueError('Unsupported fragment shape')
    if any(not re.fullmatch(r'%[A-Za-z0-9_$]+',v) for group in (d,a,b,c) for v in group):raise ValueError('Explicit registers required')
    ba,ta,bs,tb=map(int,(ba,ta,bs,tb))
    if ba>3 or bs>3 or ta>1 or tb>3:raise ValueError('Unsupported scale selector')
    slow=f'MWF_SCALAR_{index}';done=f'MWF_DONE_{index}'
    lines=['{ // Experimental native FP16 matrix reconstruction, guarded scales.',
      '.reg .b32 %mx_v,%mx_e,%mx_m,%mx_bits,%mx_tmp,%mx_sign;',
      '.reg .f32 %mx_norm,%mx_sub; .reg .pred %mx_p;',
      '.reg .b32 %mw_lane,%mw_group,%mw_col,%mw_scale_col,%mw_source,%mw_shift,%mw_src,%mw_byte;',
      '.reg .b32 %mw_a<4>,%mw_b<2>;',
      '.reg .b16 %mw_half<2>;',
      '.reg .f32 %mw_acc<4>,%mw_c<4>,%mw_v<2>,%mw_as<2>,%mw_bs<2>,%mw_scaled;',
      '.reg .pred %mw_bad,%mw_tmp;',
      'mov.u32 %mw_lane, %laneid;','and.b32 %mw_group, %mw_lane, 28;',
      'and.b32 %mw_col, %mw_lane, 3;','shl.b32 %mw_scale_col, %mw_col, 3;']
    for half in range(2):
        lines += [f'add.u32 %mw_source, %mw_group, {2*ta+half};']+scale(sa,f'%mw_as{half}','%mw_source',ba)
        lines += [f'add.u32 %mw_source, %mw_scale_col, {tb+4*half};']+scale(sb,f'%mw_bs{half}','%mw_source',bs)
    # Bounding each scale to2**[-48,48] keeps all nonzero raw format
    # products/sums normal and finite when scaling after the dot. The
    # warp-uniform fallback also handles NaN scales without divergent MMA.
    lines += ['mov.pred %mw_bad, 0;']
    for value in ('%mw_as0','%mw_as1','%mw_bs0','%mw_bs1'):
        lines += [f'setp.lt.f32 %mw_tmp, {value}, 0f27800000;',
          'or.pred %mw_bad, %mw_bad, %mw_tmp;',
          f'setp.gt.f32 %mw_tmp, {value}, 0f57800000;',
          'or.pred %mw_bad, %mw_bad, %mw_tmp;',
          f'setp.nan.f32 %mw_tmp, {value}, {value};',
          'or.pred %mw_bad, %mw_bad, %mw_tmp;']
    lines += ['vote.sync.any.pred %mw_bad, %mw_bad, -1;',f'@%mw_bad bra {slow};']
    lines += [f'mov.f32 %mw_c{i}, {c[i]};' for i in range(4)]
    lines += [f'mov.f32 %mw_acc{i}, 0f00000000;' for i in range(4)]
    # A half fragment contains row group, row group+8, then the second
    # eight-K slice. B contains two eight-K slices of the same output column.
    # Both need lane pairs regrouped from four FP8 values to two half values.
    for khalf in range(2):
        for operand,count,registers,kind in (('a',4,a,at),('b',2,b,bt)):
            for reg in range(count):
                kgroup=reg//2 if operand=='a' else reg
                original=registers[2*khalf+reg%2] if operand=='a' else registers[khalf]
                lines += ['shr.u32 %mw_source, %mw_col, 1;',
                          f'add.u32 %mw_source, %mw_source, {2*kgroup};',
                          'add.u32 %mw_source, %mw_group, %mw_source;',
                          f'shfl.sync.idx.b32 %mw_src, {original}, %mw_source, 31, -1;',
                          'and.b32 %mw_shift, %mw_col, 1;',
                          'shl.b32 %mw_shift, %mw_shift, 4;']
                for component in range(2):
                    lines += ['shr.u32 %mw_byte, %mw_src, %mw_shift;']+decode('%mw_byte',f'%mw_v{component}',kind,0)
                    if component==0:lines += ['add.u32 %mw_shift, %mw_shift, 8;']
                lines += ['cvt.rn.f16.f32 %mw_half0, %mw_v0;',
                          'cvt.rn.f16.f32 %mw_half1, %mw_v1;',
                          f'mov.b32 %mw_{operand}{reg}, {{%mw_half0, %mw_half1}};']
        acc=', '.join(f'%mw_acc{i}' for i in range(4))
        lines += [F16+' {'+acc+'}, {'+', '.join(f'%mw_a{i}' for i in range(4))+'}, {'+', '.join(f'%mw_b{i}' for i in range(2))+'}, {'+acc+'};']
    for row in range(2):
        for col in range(2):
            i=row*2+col
            lines += [f'mul.rn.f32 %mw_scaled, %mw_acc{i}, %mw_as{row};',
                      f'mul.rn.f32 %mw_scaled, %mw_scaled, %mw_bs{col};',
                      f'add.rn.f32 {d[i]}, %mw_scaled, %mw_c{i};']
    # Keep the nested fallback's scratch registers distinct from the fast
    # path's decoder registers. This changes no fallback arithmetic and avoids
    # depending on translator support for nested register-name shadowing.
    fallback = scalar_one(match).replace('%mx_', '%mw_slow_')
    return '\n'.join(lines+[f'bra {done};',slow+':',fallback,done+':','}'])


def lower(source):
    if re.search(r'%(?:mx|mw)_\w+',source):raise ValueError('Reserved scratch namespace in use')
    if re.search(r'@!?%\w+\s+'+re.escape(PREFIX),source):raise ValueError('Predicated MXF unsupported')
    index=0
    def replace(match):
        nonlocal index
        result=one(match,index);index+=1;return result
    result=PATTERN.sub(replace,source)
    if PREFIX in result:raise ValueError('Unrecognized MXF remains')
    if index:
        result=re.sub(r'ld\.global\.nc\.L1::no_allocate\.L2::cache_hint\.v4\.u32\s+(\{[^}]+\}),\s*(\[[^]]+\]),\s*%\w+\s*;',r'ld.global.nc.v4.u32 \1, \2;',result)
        result=re.sub(r'cp\.async\.(cg|ca)\.shared\.global\.L2::cache_hint\s+(\[[^]]+\]),\s*(\[[^]]+\]),\s*(4|8|16),\s*%\w+\s*;',r'cp.async.\1.shared.global \2, \3, \4;',result)
    return result,index
