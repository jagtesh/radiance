#!/usr/bin/env python3
"""Stage checksum-pinned Glimmer archive inputs; configuration owns all choices."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import os
import subprocess
import urllib.request


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('deploy/radiance-update/glimmer/inputs.json'))
    parser.add_argument('--download', action='store_true')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--plan', action='store_true', help='Run native conversion declaration only')
    action.add_argument('--convert', action='store_true', help='Write the configured native archive')
    action.add_argument('--refresh-tokenizer', action='store_true', help='Reuse all existing weight planes in place and refresh tokenizer/metadata')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(__file__).resolve().parents[1]
    if args.convert and (root / config['conversion']['output']).exists():
        raise SystemExit('Configured archive already exists; select a new output in the config before converting.')
    directory = root / config['staging_directory']
    pending = []
    for item in config['inputs']:
        path = directory / item['destination']
        if path.exists():
            if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
                raise SystemExit(f'Existing input failed verification: {path}')
            print(f'Verified {item["destination"]}', flush=True)
        else:
            pending.append(item)
    required = sum(item['bytes'] for item in pending)
    reserve = config['storage']['estimated_output_reserve_bytes'] + config['storage']['scratch_reserve_bytes']
    free = shutil.disk_usage(root).free
    print(f'Inputs pending: {required / 1024**3:.2f} GiB; output/scratch reserve: {reserve / 1024**3:.2f} GiB; free: {free / 1024**3:.2f} GiB', flush=True)
    if args.plan or args.convert or args.refresh_tokenizer:
        if pending:
            raise SystemExit('Download and verify the missing inputs before conversion.')
        conv = config['conversion']
        target = next(item for item in config['inputs'] if item['role'] == 'target')
        draft = next(item for item in config['inputs'] if item['role'] == 'draft_config')
        build = root / conv['build_directory']
        output = root / conv['output']
        partial = output.with_name(output.name + '.part')
        command = [str(build / 'bin/rad-convert'), str(directory / target['destination']),
                   '--home', str(build / 'radiance_home'),
                   '--draft-model', str((directory / draft['destination']).parent),
                   '--recipe', str(root / conv['recipe']),
                   '--max-tok', str(conv['max_tok']), '--max-seqs', str(conv['max_seqs']),
                   '--kv-cache-dtype', conv['kv_cache_dtype'], '-o', str(output if args.plan else partial)]
        for key, value in conv['metadata'].items():
            command += ['--set', f'{key}={value}']
        if conv.get('tokenizer_chain'):
            command += ['--tokenizer-chain', str(root / conv['tokenizer_chain'])]
        if args.plan:
            command += ['--plan-only']
        elif args.refresh_tokenizer:
            if not output.exists():
                raise SystemExit('No existing archive to refresh.')
            command[command.index('-o') + 1] = str(output)
            command += ['--reuse', str(output), '--in-place']
        elif free < reserve:
            raise SystemExit('Insufficient output/scratch reserve; conversion was not started.')
        environment = os.environ.copy()
        environment['OMP_NUM_THREADS'] = str(conv['threads'])
        subprocess.run(command, check=True, env=environment)
        if args.convert:
            # Publish only a complete archive. A failed conversion keeps its
            # partial file for diagnosis and cannot replace an existing archive.
            try:
                os.link(partial, output)
            except FileExistsError:
                raise SystemExit('An archive appeared at the output path; completed conversion retained as .part.')
            partial.unlink()
        return
    if not args.download:
        return
    if free < required + reserve:
        raise SystemExit('Insufficient staging space; existing files were not changed.')
    for item in pending:
        path = directory / item['destination']
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + '.part')
        url = f'https://huggingface.co/{item.get("repository", config["repository"])}/resolve/{item.get("revision", config["revision"])}/{item["filename"]}'
        print(f'Downloading {item["destination"]}', flush=True)
        h = hashlib.sha256()
        count = 0
        # A failed transfer keeps a .part file, never a seemingly complete input.
        with urllib.request.urlopen(url, timeout=120) as response, part.open('wb') as output:
            for block in iter(lambda: response.read(8 * 1024**2), b''):
                count += len(block)
                if count > item['bytes']:
                    raise SystemExit(f'Oversized response: {url}')
                h.update(block)
                output.write(block)
        if count != item['bytes'] or h.hexdigest() != item['sha256']:
            raise SystemExit(f'Download failed verification: {part}')
        part.replace(path)
        print(f'Verified {item["destination"]}', flush=True)


if __name__ == '__main__':
    main()
