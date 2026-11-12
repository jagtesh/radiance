#!/usr/bin/env python3
"""Prepare and validate a critic-enabled router config; never reload live services."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import yaml

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'work/critic-2k/config.yaml')
    args=parser.parse_args()
    if args.output.exists():
        parser.error('use a new output path')
    config=yaml.safe_load((ROOT/'deploy/llama-swap/config.yaml').read_text())
    swift=config['models']['radiance-swift']
    swift['cmd']=swift['cmd'].replace('profiles/radiance-swift.json','profiles/radiance-swift-with-critic.json')
    swift.setdefault('filters',{}).setdefault('setParamsByID',{})['radiance-swift-critic-2k']={
        'request_class':'critic'}
    # The private route bypasses the public global admission semaphore. Keep
    # enough shared proxy admissions for both bounded native queues (5 + 8).
    swift['concurrencyLimit']=max(swift.get('concurrencyLimit',0),32)
    config['includeAliasesInList']=False
    ignore=config.setdefault('upstream',{}).setdefault('ignorePaths',[
        r'.*\.(js|json|css|png|gif|jpg|jpeg|ico|txt)$'])
    for pattern in ('^/internal/critic/','^/server_info$'):
        if pattern not in ignore:
            ignore.append(pattern)
    binary=ROOT/'work/critic-2k/bin/radiance'
    binary.parent.mkdir(parents=True,exist_ok=True)
    if binary.exists():
        raise FileExistsError(binary)
    help_text=subprocess.check_output([str(ROOT/'build/bin/radiance'),'--help'],text=True,
        stderr=subprocess.STDOUT)
    if '--critic-concurrency' not in help_text:
        raise ValueError('build/bin/radiance has no critic reservation support')
    shutil.copy2(ROOT/'build/bin/radiance',binary)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as output:
        yaml.safe_dump(config,output,sort_keys=False)
    subprocess.run([str(ROOT/'runtime/llama-swap/llama-swap'),'-config',str(args.output),'-validate'],check=True)
    files=[p for p in (ROOT/'core').rglob('*') if p.suffix in ('.cpp','.h')]
    files.extend([ROOT/'deploy/llama-swap/profiles/radiance-swift-with-critic.json',Path(__file__)])
    receipt=dict(binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        candidate_config_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        normal_concurrency=1,critic_concurrency=1,critic_queue_depth=8,
        critic_max_prompt_tokens=2048,critic_max_output_tokens=128,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        services_reloaded=False,model_weights_copied=False,
        activation_note='One backend restart is required to declare N+1 sequence buffers; live conversation KV will be lost.')
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(candidate=str(args.output),binary=str(binary),services_reloaded=False)))


if __name__=='__main__': main()
