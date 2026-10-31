#!/usr/bin/env python3
"""Hash-pinned native forest/scheduler/drafter/RoPE inspection; never execute the engine."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from host_parity_audit import checked_image, read_address, direct_calls

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    'forest_wide_cost': 'megacapybara::Engine::forest_wide_cost(',
    'round_cost': 'megacapybara::Engine::round_cost(',
    'lin_cost': 'megacapybara::Engine::lin_cost(',
    'round_prior': 'megacapybara::Engine::round_prior(',
    'note_round': 'megacapybara::Engine::note_round(',
    'costr_est': 'megacapybara::Engine::costr_est(',
    'choose_drafts': 'megacapybara::Engine::choose_drafts(',
    'choose_ragged': 'megacapybara::Engine::choose_ragged(',
    'choose_tree_nodes': 'megacapybara::Engine::choose_tree_nodes(',
    'round_forest': 'megacapybara::Engine::round_forest(',
    'round_tree': 'megacapybara::Engine::round_tree(',
    'engine_loop': 'megacapybara::Engine::loop(',
    'engine_admit': 'megacapybara::Engine::admit(',
    'kv_schedule': 'megacapybara::Engine::kv_schedule(',
    'queue_ranks': 'megacapybara::Engine::queue_ranks(',
    'prefill_drafter': 'megacapybara::Engine::prefill_drafter(',
    'decoder_verify_forest': 'megacapybara::Decoder::verify_forest(',
    'decoder_commit_forest': 'megacapybara::Decoder::commit_forest(',
    'decoder_commit_path': 'megacapybara::Decoder::commit_path(',
    'decoder_verify_slot': 'megacapybara::Decoder::verify_slot(',
    'decoder_verify_tree_gpu': 'megacapybara::Decoder::verify_tree_gpu(',
    'drafter_enqueue_context': 'megacapybara::Drafter::enqueue_context(',
    'drafter_context_update': 'megacapybara::Drafter::context_update(',
    'drafter_context_evict': 'megacapybara::Drafter::ctx_evict(',
    'drafter_add_context_rows': 'megacapybara::Drafter::add_context_rows(',
    'drafter_enqueue_draft': 'megacapybara::Drafter::enqueue_draft(',
    'drafter_propose_batch': 'megacapybara::Drafter::propose_batch_async(',
    'drafter_tree_scores_batch': 'megacapybara::Drafter::tree_scores_batch_async(',
    'drafter_read_proposals': 'megacapybara::Drafter::read_proposals(',
    'drafter_save_context': 'megacapybara::Drafter::save_context(',
    'drafter_restore_context': 'megacapybara::Drafter::restore_context(',
    'rope_table': 'megacapybara::kernels::rope_table(',
    'm35_rope_table': 'megacapybara::kernels::m35::rope_table(',
    'draft_context_kv': 'megacapybara::kernels::dflash::context_kv(',
    'draft_block_qkv': 'megacapybara::kernels::dflash::block_qkv(',
    'draft_prepare': 'megacapybara::kernels::dflash::prepare(',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--decompiled', type=Path, help='Hash and check one complete headless inspection output')
    ap.add_argument('--engine', type=Path, default=ROOT / 'build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    data = checked_image(args.engine)
    symbols = json.loads((ROOT / 'experiments/megacapybara/recovered-v1.38/host-symbols.json').read_text())
    result = {'engine_sha256': hashlib.sha256(data).hexdigest(), 'engine_executed': False,
              'gpu_initialized': False, 'functions': {}, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    targets = []
    for label, prefix in METHODS.items():
        found = [s for s in symbols if s['parameter_signature'].startswith(prefix)
                 and '[clone' not in s['parameter_signature'] and '::{lambda' not in s['parameter_signature']]
        unique = {s['address']: s for s in found}
        if len(unique) != 1: raise ValueError((label, 'ambiguous or missing exact method'))
        row = next(iter(unique.values())); address, size = row['address'], row['size']
        assembly = subprocess.check_output(['objdump', '-d', '-C', '--no-show-raw-insn',
            f'--start-address={address:#x}', f'--stop-address={address+size:#x}', str(args.engine)], text=True)
        (args.out / f'{label}.asm').write_text(assembly)
        result['functions'][label] = dict(row, body_sha256=hashlib.sha256(read_address(data, address, size)).hexdigest(),
            disassembly_sha256=hashlib.sha256(assembly.encode()).hexdigest(), direct_calls=direct_calls(assembly))
        prototype = {'forest_wide_cost':'d:p,i,i', 'round_cost':'d:p,i,i',
                     'lin_cost':'d:p,i', 'round_prior':'d:i,i', 'costr_est':'d:p,i,i',
                     'note_round':'v:p,i,i,d,b', 'choose_drafts':'i:p,i,p'}.get(label)
        targets.append(f'{label}\t{address:x}\t{size:x}' + ('\t' + prototype if prototype else ''))
    (args.out / 'targets.tsv').write_text('\n'.join(targets) + '\n')
    (args.out / 'static-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    if args.decompiled:
        outputs = {label: args.decompiled / (label + '.c') for label in METHODS}
        if not all(p.is_file() for p in outputs.values()): raise ValueError('Incomplete decompiler output')
        result['decompiled'] = {label: {'file': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                                for label, p in outputs.items()}
        result['decompiler_script_sha256'] = hashlib.sha256(Path(__file__).with_name('RecoverForest.java').read_bytes()).hexdigest()
        result['limits'] = ['Decompiler inspection, not original source or a portable class ABI.',
                            'Only seven scheduler prototypes were manually assigned; others need assembly-level type checks.',
                            'Cold exception paths and indirect calls may be misrepresented.']
        (args.out / 'decompilation-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'functions': len(targets), 'engine_executed': False, 'targets': str(args.out / 'targets.tsv')}))


if __name__ == '__main__': main()
