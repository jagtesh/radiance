#!/usr/bin/env python3
"""Bounded capacity16 GDN Q/K padding removal, pending whole-kernel GPU validation.

Retains original pointer arithmetic through two virtual shared address ranges;
each Q/K access maps the original168-float row and20-float padded
column groups to128contiguous floats. Other shared buffers remain unchanged.
This favors explicit correctness over address-calculation performance.
"""
import hashlib,re

ORIGINAL_SHA256='c333753c35f535af797aa6677c1160bb2f8d8dafb123c71780918bad5e01ba9a'


def compact(source):
    pattern=r'(_\w+28deltanet_verify_multi_kernelILi16ELb0E\w+E2(qs|ks))\[10752\]'
    arrays=dict((kind,name) for name,kind in re.findall(pattern,source))
    if set(arrays)!={'qs','ks'}:raise ValueError('Expected original capacity16 Q/K declarations')
    if '%cg_' in source:raise ValueError('Reserved namespace in use')
    original_sha=hashlib.sha256(source.encode()).hexdigest()
    if original_sha!=ORIGINAL_SHA256:raise ValueError('Original capacity16 entry hash mismatch')
    result=source
    for kind,name in arrays.items():
        result,n=re.subn(re.escape(name)+r'\[10752\]',name+'[8192]',result)
        if n!=1:raise ValueError('Unexpected declaration count')
        result,n=re.subn(r'mov.u32\s+(%\w+),\s*'+re.escape(name)+r';',lambda m:'mov.u32 '+m[1]+', '+str(0x100000 if kind=='qs' else 0x200000)+';',result)
        if n!={'qs':19,'ks':20}[kind]:raise ValueError('Unexpected shared pointer initialization count')
    count=0
    def access(m):
        nonlocal count
        instruction,address=m[1],m[2]
        if not address.startswith('%'):return m[0]
        normalized=address.replace('+-','-')
        if not re.fullmatch(r'%r\d+(?:[+-]\d+)?',normalized):raise ValueError(('Unrecognized shared address',address))
        label=f'CG_ACCESS_{count}';count+=1
        parts=re.fullmatch(r'(%r\d+)([+-]\d+)?',normalized)
        init='mov.u32 %cg_addr, '+parts[1]+';' if not parts[2] else 'add.u32 %cg_addr, '+parts[1]+', '+str(int(parts[2]))+';'
        body=['{ .reg .b32 %cg_addr,%cg_base,%cg_rel,%cg_row,%cg_col,%cg_group,%cg_offset;',
              '.reg .pred %cg_virtual,%cg_key;',init,
              'setp.ge.u32 %cg_virtual, %cg_addr, 1048576;',f'@!%cg_virtual bra {label};',
              'setp.ge.u32 %cg_key, %cg_addr, 2097152;',
              'selp.u32 %cg_base, 2097152, 1048576, %cg_key;',
              'sub.u32 %cg_rel, %cg_addr, %cg_base;',
              'div.u32 %cg_row, %cg_rel, 672;','rem.u32 %cg_col, %cg_rel, 672;',
              'shr.u32 %cg_col, %cg_col, 2;','div.u32 %cg_group, %cg_col, 20;',
              'mul.lo.u32 %cg_group, %cg_group, 4;','sub.u32 %cg_col, %cg_col, %cg_group;',
              'shl.b32 %cg_col, %cg_col, 2;','mad.lo.u32 %cg_offset, %cg_row, 512, %cg_col;',
              f'mov.u32 %cg_base, {arrays["ks"]};',f'mov.u32 %cg_rel, {arrays["qs"]};',
              'selp.u32 %cg_base, %cg_base, %cg_rel, %cg_key;',
              'add.u32 %cg_addr, %cg_base, %cg_offset;',label+':',
              instruction.replace('['+address+']','[%cg_addr]'),'}']
        return '\n'.join(body)
    # Original v2/v4 accesses are naturally aligned and cannot cross the
    # four-float padding after a sixteen-float data group. Mapping their first
    # address therefore preserves each complete vector and its alignment.
    result=re.sub(r'((?:@!?%\w+\s+)?(?:ld|st)\.shared\.(?:v[24]\.)?(?:f32|u32)\s+[^;\n]*?\[([^]]+)\][^;\n]*;)',access,result)
    if count!=387:raise ValueError(('Unexpected mapped shared access count',count))
    return result,dict(original_sha256=original_sha,changed_sha256=hashlib.sha256(result.encode()).hexdigest(),mapped_shared_accesses=count,static_bytes_saved=5120,dynamic_bytes=32768,total_shared_bytes=62400,validated=False)
