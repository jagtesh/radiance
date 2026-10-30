#!/usr/bin/env python3
"""Save experiment-local ZLUDA cache AMD ELFs and exact compilation provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import subprocess

from isolate import SYMBOL,WALK_SYMBOL

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('database',type=Path)
ap.add_argument('--out',required=True,type=Path)
a = ap.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
db = sqlite3.connect(a.database.resolve().as_uri()+'?mode=ro',uri=True)
rows = db.execute('select id,hash,compiler_version,zluda_version,device,backend_key,binary from modules').fetchall()
manifest = []
for id_,key,compiler,version,device,backend,binary in rows:
    if binary[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H',binary,18)[0] != 224:
        raise ValueError('cache payload is not ELF64 AMDGPU')
    label = 'pairs' if SYMBOL.encode() in binary else 'walk' if WALK_SYMBOL.encode() in binary else 'smoke'
    filename = f'{id_:03d}-{label}.hsaco'
    path = a.out/filename
    path.write_bytes(binary)
    info = {'file':filename,'cache_key':key,'compiler':compiler,'zluda_commit':version,
            'device':device,'backend_key':backend,'bytes':len(binary),
            'sha256':hashlib.sha256(binary).hexdigest(),'elf_machine':224}
    for name,command in [('elf',['readelf','-h','-n',str(path)]),('symbols',['nm','--defined-only',str(path)])]:
        p = subprocess.run(command,capture_output=True,text=True,check=True)
        (a.out/(filename+'.'+name+'.txt')).write_text(p.stdout)
    manifest.append(info)
(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest))
