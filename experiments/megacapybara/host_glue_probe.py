#!/usr/bin/env python3
"""Execute selected original host glue with explicit recording-only backends; no GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from host_parity_audit import checked_image, read_address

ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = {'enqueue_verify':(0x21c2c0,786),'tree_scores':(0x236b30,282),
             'context_update':(0x2375f0,1508),'save_context':(0x236430,420),
             'restore_context':(0x2365e0,404),'propose_async':(0x238fc0,142),
             'stream':(0x115b60,12),'make_children':(0xd79e0,1826),
             'child_sort':(0xd7550,1158),'commit_forest':(0x21cdb0,1444),
             'history_rows':(0xd4e00,72),'history_one':(0xd4dd0,39)}
SUPPORT = {0x2194e0:'forward',0x42def0:'splits',0x406510:'norm',0x3705f0:'norm35',
           0x21bbb0:'head',0x404f50:'argmax',0x36f030:'argmax35',0x504810:'copy',
           0x4086c0:'topk',0x458dd0:'pairs',0x2363d0:'check',0x507200:'event',
           0x507620:'wait',0x236780:'context',0x2edd0:'unsupported',
           0x2e2d0:'exp',0x2ec80:'memmove',0x2f2c0:'memcpy',0x51a750:'new_bytes',0x518ac0:'delete_sized',
           0x21b800:'check',0x402b20:'compact',0x36cc10:'compact35'}


def extract(engine, header):
    image=checked_image(engine); chunks=[]; report={'functions':{},'unexecuted_external_calls':[],'backend_substitutions':SUPPORT}
    starts={a for a,_ in FUNCTIONS.values()}; direct=set(); readonly=set()
    for label,(at,size) in FUNCTIONS.items():
        body=read_address(image,at,size)
        asm=subprocess.check_output(['objdump','-d','-C','--no-show-raw-insn',f'--start-address={at:#x}',f'--stop-address={at+size:#x}',str(engine)],text=True)
        direct.update(int(x,16) for x in re.findall(r'\b(?:call|jmp)\s+([0-9a-f]+) <',asm) if not at<=int(x,16)<at+size)
        chunks.append((label,at,body,True))
        if label in ('make_children','child_sort','commit_forest'):
            for ref in re.findall(r'\(%rip\).*?# ([0-9a-f]+) ',asm):
                address=int(ref,16)
                if not 0x5ff000<=address<0x651000:raise ValueError(('unreviewed readonly RIP reference',ref))
                readonly.add(address&~4095)
        report['functions'][label]={'address':hex(at),'size':size,'sha256':hashlib.sha256(body).hexdigest()}
    # Unselected graph-cache/error branches are trap backends, never silently emulated.
    traps=sorted(direct-starts-set(SUPPORT));report['unexecuted_external_calls']=[hex(x) for x in traps]
    for at in sorted(readonly):chunks.append((f'rodata_{at:x}',at,read_address(image,at,4096),False))
    report['readonly_pages']=[hex(at) for at in sorted(readonly)]
    lines=['#pragma once','#include <cstddef>','#include <cstdint>','namespace mc_glue_original {']
    for label,at,body,code in chunks:
        lines += [f'inline constexpr std::size_t {label}_address={at:#x};',f'inline constexpr unsigned char {label}_bytes[]={{']
        lines += [','.join(f'0x{b:02x}' for b in body[i:i+24])+',' for i in range(0,len(body),24)]
        lines += ['};']
    lines += ['struct Slice {std::size_t address,size; const unsigned char* bytes;bool executable;};','inline constexpr Slice slices[]={']
    lines += [f'{{{at:#x},sizeof({label}_bytes),{label}_bytes,{str(code).lower()}}},' for label,at,body,code in chunks]
    lines += ['};','inline constexpr std::size_t trap_addresses[]={'+','.join(hex(x) for x in traps)+'};','}']
    header.write_text('\n'.join(lines)+'\n'); return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine',type=Path,default=ROOT/'build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara')
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False); build=ROOT/'build/megacapybara-host-glue'/args.out.name;build.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).with_suffix('.cpp'); paths=[Path(__file__),source,Path(__file__).with_name('host_glue.hpp')]
    report={'passed':False,'gpu_initialized':False,'cuda_or_hip_runtime_loaded':False,
            'scope':'Unchanged selected CPU glue bodies, recording backend substitutions and bounded object views; not GPU execution or full inference',
            'engine_sha256':hashlib.sha256(checked_image(args.engine)).hexdigest(),
            'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    try:
        header=build/'glue_slices.hpp';report.update(extract(args.engine,header))
        report['generated_header_sha256']=hashlib.sha256(header.read_bytes()).hexdigest()
        executable=build/'host_glue_probe'
        command=['c++','-O2','-std=c++20','-ffp-contract=off','-Wall','-Wextra','-Werror','-I'+str(build),'-I'+str(source.parent),str(source),'-o',str(executable)]
        report['compile_command']=command
        result=subprocess.run(command,capture_output=True,text=True,timeout=90)
        (args.out/'build.stdout').write_text(result.stdout);(args.out/'build.stderr').write_text(result.stderr);result.check_returncode()
        report['executable_sha256']=hashlib.sha256(executable.read_bytes()).hexdigest()
        result=subprocess.run([str(executable)],capture_output=True,text=True,timeout=30)
        (args.out/'probe.stdout').write_text(result.stdout);(args.out/'probe.stderr').write_text(result.stderr)
        report['returncode']=result.returncode;result.check_returncode();report['checks']=json.loads(result.stdout);report['passed']=report['checks']['passed']
    finally:(args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'checks':report['checks']}))


if __name__=='__main__':main()
