#!/usr/bin/env python3
"""Explicit x2-transposed shared matrix loads, absent from ZLUDA's helpers.

PTX m8n8 b16: lanes 0..7 and 8..15 provide the two matrices' row
addresses. Each output lane receives two vertically adjacent halfwords.
Only the exact unpredicated, 32-bit shared-address form is supported.
"""
import re

OPCODE='ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16'


def lower(text):
    if '%ml_' in text: raise ValueError('reserved scratch namespace')
    count=0
    def replace(m):
        nonlocal count
        line=m[0]
        match=re.fullmatch(re.escape(OPCODE)+r'\s+\{\s*(%\w+)\s*,\s*(%\w+)\s*\},\s*\[\s*(%\w+)\s*\];',line.strip())
        if not match: raise ValueError('unsupported ldmatrix form: '+line)
        d0,d1,addr=match.groups();count+=1
        lines=['{','.reg .b32 %ml_lane,%ml_row,%ml_col,%ml_src,%ml_addr,%ml_lo,%ml_hi; .reg .b32 %ml_out<2>;',
               'mov.u32 %ml_lane,%laneid;','and.b32 %ml_row,%ml_lane,3;',
               'shl.b32 %ml_row,%ml_row,1;','shr.u32 %ml_col,%ml_lane,2;',
               'shl.b32 %ml_col,%ml_col,1;']
        for i in range(2):
            lines += [f'add.u32 %ml_src,%ml_row,{i*8};',
                f'shfl.sync.idx.b32 %ml_addr,{addr},%ml_src,31,0xffffffff;',
                'add.u32 %ml_addr,%ml_addr,%ml_col;','ld.shared.u16 %ml_lo,[%ml_addr];',
                'add.u32 %ml_src,%ml_src,1;',
                f'shfl.sync.idx.b32 %ml_addr,{addr},%ml_src,31,0xffffffff;',
                'add.u32 %ml_addr,%ml_addr,%ml_col;','ld.shared.u16 %ml_hi,[%ml_addr];',
                'shl.b32 %ml_hi,%ml_hi,16;',f'or.b32 %ml_out{i},%ml_lo,%ml_hi;']
        lines += [f'mov.b32 {d0},%ml_out0;',f'mov.b32 {d1},%ml_out1;','}']
        return '\n'.join(lines)
    result=re.sub(r'^.*'+re.escape(OPCODE)+r'.*$',replace,text,flags=re.M)
    return result,count
