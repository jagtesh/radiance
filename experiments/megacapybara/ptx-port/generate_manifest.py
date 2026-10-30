#!/usr/bin/env python3
"""Hash the completed local translation experiment and retain upstream license."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--results',required=True,type=Path)
a = ap.parse_args()
out = a.results/'artifact-manifest.json'
if out.exists(): raise FileExistsError(out)
source = Path(__file__).resolve().parent
license_path = source.parent/'recovered-v1.38/LICENSE.MegaCapybara.txt'
(a.results/'LICENSE.MegaCapybara.txt').write_bytes(license_path.read_bytes())
digest = lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
paths = [p for root in (source,a.results) for p in root.rglob('*')
         if p.is_file() and '__pycache__' not in p.parts]
def git(*args):
    return subprocess.check_output(['git','-C','build/megacapybara-release/zluda-source',*args],text=True).strip()
report = {
    'base_radiance_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    'offline_zoc_source_commit':git('rev-parse','HEAD'),
    'offline_zoc_required_llvm':git('ls-tree','HEAD','ext/llvm-project'),
    'zluda_runtime_commit':'3fe12063f4b864f39376718bb212c6b80a55cab3',
    'original_engine_sha256':digest(Path('build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara')),
    'zluda_v6_archive_sha256':digest(Path('/tmp/mc-ptx-translation-XhgeSG/zluda-linux-v6.tar.gz')),
    'sha256':{str(p):digest(p) for p in sorted(paths)},
    'scope':'Isolated selectors only. Not an AMD inference-engine port or a serving-speed result.',
}
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'files_hashed':len(paths),'manifest':str(out)}))
