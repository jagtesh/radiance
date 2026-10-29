"""Bounded extraction of AbHuman validation images; no full archive download."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
from hadm_checkpoint_inspect import RemoteFile

ROOT = Path('build/research/critic-candidates-02')
BASE = 'https://huggingface.co/datasets/Enderfga/HumanRefiner/resolve/15b408cfde8c33cf6bb5b25114206c8b78b3e571/'
out = ROOT / 'abhuman-holdout'
out.mkdir(exist_ok=True)
remote = RemoteFile(BASE + 'val.zip', budget=32 * 1024**2)
with zipfile.ZipFile(remote) as archive:
    names = archive.namelist()
    print('entries', len(names), names[:12], flush=True)
    images = sorted(name for name in names if name.lower().endswith(('.jpg', '.png', '.jpeg')))[:12]
    rows = []
    for name in images:
        info = archive.getinfo(name)
        assert info.file_size < 4 * 1024**2
        data = archive.read(name)
        destination = out / Path(name).name
        destination.write_bytes(data)
        possible = [n for n in names if n.endswith('/' + Path(name).stem + '.txt')]
        labels = archive.read(possible[0]).decode() if possible else None
        rows.append({'source': name, 'image': destination.name, 'source_labels': labels,
                     'sha256': hashlib.sha256(data).hexdigest()})
        print(name, labels, flush=True)
    (out / 'source-labels.json').write_text(json.dumps({'transfer_bytes': remote.transferred, 'rows': rows}, indent=2))
with urllib.request.urlopen(BASE + 'data.yaml', timeout=60) as response:
    (out / 'data.yaml').write_bytes(response.read(65536))
