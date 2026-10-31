#!/usr/bin/env python3
"""Remove the original FP16 attention tile's eight-halfword row padding.

Hash-pinned to one recovered entry. Q[64,264],K[32,264],V[32,264]
become Q[64,256],K[32,256],V[32,256]:67584 ->65536 shared bytes.
All shared load/store addresses change together; matrix coordinates do not.
This removes a bank-conflict optimization, not attention work.
"""
import hashlib,re

ORIGINAL='bda98b36f225531957775f3625fe50fd29ab249c7cd29ef3f0e7ccbfdaef3c31'


def compact(body):
    if hashlib.sha256(body.encode()).hexdigest()!=ORIGINAL:raise ValueError('unsupported original attention entry')
    counts={}
    def mad(m):
        value=int(m[2]);counts[value]=counts.get(value,0)+1
        return m[1]+str({264:256,528:512}[value])+m[3]
    body=re.sub(r'(^mad\.lo\.s32[^\n]*, )(264|528)(, %\w+;)',mad,body,flags=re.M)
    def add(m):
        value=int(m[2]);tile,remainder=divmod(value,4224)
        # Exactly the existing shared eight-row offsets or K/V base offsets.
        if value in (33792,50688) or tile in (1,2,3) and remainder<=496:
            counts[value]=counts.get(value,0)+1
            return m[1]+str(tile*4096+remainder)+';'
        raise ValueError('unexpected large add immediate')
    body=re.sub(r'(^add\.s32[^\n]*, )(\d{4,});',add,body,flags=re.M)
    # Predicated out-of-range K/V rows use folded offsets in the store itself.
    for old,new in ((33792,32768),(50688,49152)):
        pattern=r'(^st\.shared\.v4\.u32 \[%\w+\+)'+str(old)+r'(\])'
        body,n=re.subn(pattern,lambda m:m[1]+str(new)+m[2],body,flags=re.M)
        assert n==4
        counts[f'folded_store_{old}']=n
    assert counts[264]==10 and counts[528]==1 and counts[33792]==5 and counts[50688]==5
    return body,counts
