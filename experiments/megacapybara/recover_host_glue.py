#!/usr/bin/env python3
"""Recover native host glue and virtual dispatch from the pinned MC executable."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from host_parity_audit import checked_image, read_address, direct_calls
from recover_native_forest import METHODS

ROOT = Path(__file__).resolve().parents[2]
EXTRA = {
    'decoder_forward': ('megacapybara::Decoder::forward(', 'v:p,i,b,b,i'),
    'decoder_enqueue_verify': ('megacapybara::Decoder::enqueue_verify(', 'v:p,i,i,b,i'),
    'decoder_verify_graph': ('megacapybara::Decoder::verify_graph(', 'v:p,i,i,b,b,i'),
    'decoder_verify_outputs': ('megacapybara::Decoder::verify_outputs(', 'v:p,i,p,p'),
    'decoder_alloc_tree': ('megacapybara::Decoder::alloc_tree(', 'v:p'),
    'decoder_alloc_verify': ('megacapybara::Decoder::alloc_verify(', 'v:p'),
    'decoder_commit_batch': ('megacapybara::Decoder::commit_batch(', 'v:p,p'),
    'drafter_make_graph': ('megacapybara::Drafter::make_draft_graph(', 'p:p,i'),
    'drafter_tree_scores_async': ('megacapybara::Drafter::tree_scores_async(', 'v:p,i,i'),
    'drafter_propose_async': ('megacapybara::Drafter::propose_async(', 'v:p,i,i,f,u,f'),
    'drafter_add_context': ('megacapybara::Drafter::add_context(', 'v:p,i,i'),
    'drafter_set_slot': ('megacapybara::Drafter::set_slot(', 'v:p,i'),
    'engine_advance': ('megacapybara::Engine::advance(', '?:p,p,p,p,i,b'),
    'engine_close_round': ('megacapybara::Engine::close_round(', '?:p,p,p,p,p'),
    'engine_prefill_done': ('megacapybara::Engine::prefill_done(', '?:p,p,i,i'),
    'kernel_tree_builder': ('megacapybara::kernels::build_draft_tree(', 'v:p,p,i,p,p,p,p'),
    'kernel_kv_compact': ('megacapybara::kernels::kv_compact(', 'v:p,i,i,i,p,u,p,i'),
}
PROTOTYPES = {
    'round_forest':'v:p,p', 'round_tree':'v:p,p',
    'decoder_verify_forest':'v:p,p,i,p,p,p,p',
    'decoder_commit_forest':'v:p,p,p,p', 'decoder_commit_path':'v:p,p,i,p',
    'decoder_verify_tree_gpu':'v:p,i,i,i,p,p,p,p,f,u,p,f',
    'drafter_propose_batch':'v:p,p,i', 'drafter_tree_scores_batch':'v:p,p,i',
    'drafter_context_update':'v:p,i,i,i,i',
    'drafter_add_context_rows':'v:p,i,p,i,p,p,p',
    'drafter_enqueue_context':'v:p,i,i,i,b,i', 'drafter_enqueue_draft':'v:p,i',
    'drafter_save_context':'v:p,p', 'drafter_restore_context':'v:p,p',
    'drafter_read_proposals':'v:p,p,i', 'prefill_drafter':'?:p,p,i,i',
    'rope_table':'v:p,p,i,i,u,f,f,p,p', 'm35_rope_table':'v:p,p,i,i,u,f,f,p,p',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', type=Path, default=ROOT / 'build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--decompiled', type=Path)
    args = ap.parse_args(); image = checked_image(args.engine)
    args.out.mkdir(parents=True, exist_ok=True)
    raw = subprocess.check_output(['nm','-S','--defined-only',str(args.engine)],text=True)
    all_symbols = []
    for line in raw.splitlines():
        m = re.fullmatch(r'([0-9a-f]+) ([0-9a-f]+) (\S) (.+)',line)
        if m: all_symbols.append({'address':int(m[1],16),'size':int(m[2],16),'kind':m[3],'mangled':m[4]})
    names = subprocess.check_output(['c++filt'],input='\n'.join(s['mangled'] for s in all_symbols)+'\n',text=True).splitlines()
    for s,n in zip(all_symbols,names): s['signature'] = n
    by_address = {}
    for s in all_symbols: by_address.setdefault(s['address'],[]).append(s)
    roots = dict((k,(p,PROTOTYPES.get(k))) for k,p in METHODS.items()); roots.update(EXTRA)
    selected = {}
    for label,(prefix,prototype) in roots.items():
        matches = {s['address']:s for s in all_symbols if s['kind'] in 'tTW' and s['signature'].startswith(prefix)
                   and '[clone' not in s['signature'] and '::{lambda' not in s['signature']}
        if len(matches) != 1: raise ValueError((label,len(matches)))
        s = dict(next(iter(matches.values()))); s['prototype'] = prototype; selected[label] = s
    # Exact lambda callbacks carry host orchestration omitted from a top-level-only pass.
    for s in all_symbols:
        if s['kind'] not in 'tTW' or '[clone .cold]' in s['signature']: continue
        if ('round_forest(' in s['signature'] and '::operator()' in s['signature']) or (
            '_M_invoke(' in s['signature'] and any(x in s['signature'] for x in (
                'Decoder::verify_forest(', 'Decoder::commit_forest(', 'Drafter::make_draft_graph(',
                'Drafter::context_update(', 'Engine::round_tree(', 'Engine::round_forest('))):
            if s['address'] not in {x['address'] for x in selected.values()}:
                selected[f'callback_{s["address"]:x}'] = dict(s,prototype=None)
    vtables = []
    wanted = {'megacapybara::Decoder','megacapybara::Drafter','megacapybara::Drafter35',
              'megacapybara::DrafterFlash','megacapybara::flash::FlashDecoder'}
    for s in all_symbols:
        if not s['signature'].startswith('vtable for '): continue
        cls = s['signature'][11:]
        if cls not in wanted: continue
        values = struct.unpack('<'+'Q'*(s['size']//8),read_address(image,s['address'],s['size']))
        assert values[0] == 0, 'Only primary zero-offset Itanium vtables audited'
        slots = []
        for i,pointer in enumerate(values[2:]):
            targets = by_address.get(pointer,[])
            slots.append({'vptr_offset':hex(i*8),'target':hex(pointer),
                          'symbols':[t['signature'] for t in targets]})
        vtables.append({'class':cls,'address':hex(s['address']),'vptr_address':hex(s['address']+16),'slots':slots})
    assert len(vtables) == len(wanted)
    report = {'engine_sha256':hashlib.sha256(image).hexdigest(),'engine_executed':False,
              'gpu_initialized':False,'vtables':vtables,'functions':{},
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope':'Static native bodies, explicit callbacks and dispatch tables; no whole-engine execution proof'}
    targets = []; asm_dir = args.out/'assembly'; asm_dir.mkdir(exist_ok=True)
    for label,s in selected.items():
        at,size = s['address'],s['size']
        asm = subprocess.check_output(['objdump','-d','-C','--no-show-raw-insn',f'--start-address={at:#x}',f'--stop-address={at+size:#x}',str(args.engine)],text=True)
        (asm_dir/(label+'.asm')).write_text(asm)
        indirect = []
        for line in asm.splitlines():
            m = re.match(r'\s*([0-9a-f]+):\s+(call|jmp)\s+\*(.+)',line)
            if m: indirect.append({'site':hex(int(m[1],16)),'opcode':m[2],'operand':m[3]})
        report['functions'][label] = dict(s,body_sha256=hashlib.sha256(read_address(image,at,size)).hexdigest(),
            assembly_sha256=hashlib.sha256(asm.encode()).hexdigest(),direct_calls=direct_calls(asm),
            indirect_transfers=indirect)
        targets.append(f'{label}\t{at:x}\t{size:x}' + ('\t'+s['prototype'] if s['prototype'] else ''))
    (args.out/'targets.tsv').write_text('\n'.join(targets)+'\n')
    if args.decompiled:
        report['decompiler_script_sha256'] = hashlib.sha256(Path(__file__).with_name('RecoverForest.java').read_bytes()).hexdigest()
        report['decompiled'] = {}
        for label in selected:
            p = args.decompiled/(label+'.c')
            if not p.is_file(): raise ValueError(('Missing decompilation',label))
            report['decompiled'][label] = {'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'functions':len(selected),'vtables':len(vtables),'decompiled':len(report.get('decompiled',{}))}))


if __name__ == '__main__': main()
