"""Download pinned original checkpoints; put seven source shards on tmpfs."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess

os.environ['HF_HOME'] = str(Path(__file__).resolve().parent / '.hf-cache')
os.environ['HF_XET_HIGH_PERFORMANCE'] = '1'
os.environ['HF_XET_CACHE'] = str(Path(__file__).resolve().parent / '.hf-cache' / 'xet')
os.environ['HF_XET_CHUNK_CACHE_SIZE_BYTES'] = '0'
os.environ.pop('HF_HUB_DISABLE_XET', None)

ROOT = Path(__file__).resolve().parent
TMP = Path('/tmp/radiance-swift-abliterated-source')
SOURCE_REPO = 'grimlee/Swift-1.5-Qwen3.8-27B-Abliterated'
SOURCE_REV = '0e35abf5d32233d3b574ed1b8951264221b8872d'
DRAFT_REPO = 'incoai/Qwen3.8-27B-DFlash2'
DRAFT_REV = '015e795645c74b1a0eeef3b570031fb62e769bc5'

def get(repo, rev, name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size:
        print(f'Exists: {dest}', flush=True)
        return
    subprocess.run(['/opt/lucebox-python/bin/hf', 'download', repo, name,
                    '--revision', rev, '--local-dir', str(dest.parent),
                    '--max-workers', '2'], check=True)
    print(f'Downloaded {name}: {dest.stat().st_size:,} bytes', flush=True)

for name in ['config.json', 'model.safetensors.index.json', 'tokenizer.json',
             'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json',
             'LICENSE', 'LICENSE-APACHE-2.0', 'NOTICE']:
    get(SOURCE_REPO, SOURCE_REV, name, ROOT / 'source' / name)
get(DRAFT_REPO, DRAFT_REV, 'config.json', ROOT / 'draft' / 'config.json')

shards = sorted(set(json.loads((ROOT / 'source' / 'model.safetensors.index.json').read_text())['weight_map'].values()))
jobs = []
for i, name in enumerate(shards):
    dest = TMP / name if i < 7 else ROOT / 'source' / name
    if i < 7:
        link = ROOT / 'source' / name
        if not link.is_symlink():
            link.symlink_to(dest)
    jobs.append((SOURCE_REPO, SOURCE_REV, name, dest))
jobs.append((DRAFT_REPO, DRAFT_REV, 'model.safetensors', ROOT / 'draft' / 'model.safetensors'))
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(lambda args: get(*args), jobs))
print('All checkpoint downloads complete.', flush=True)
