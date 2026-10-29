"""Fetch only inference tensors from the official HADM training checkpoint.

Hard limits: <1.6 GB output, <1.8 GB transferred, >3 GB disk headroom.
Uses bounded HTTP ranges, ZIP CRC verification and a restricted metadata reader.
EMA parameters override model parameters; model-only buffers are retained.
No training checkpoint is written and no pickle code is executed.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import struct
import zipfile
import zlib
from hadm_checkpoint_inspect import Metadata, RemoteFile, URL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', default=URL)
    args = parser.parse_args()
    assert not args.output.exists(), 'Refusing to overwrite research weights'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    remote = RemoteFile(args.url, budget=1_800_000_000)
    with zipfile.ZipFile(remote) as archive:
        name = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        prefix = name.removesuffix('data.pkl')
        state = Metadata(io.BytesIO(archive.read(name))).load()
        merged = {**state['model'], **state['ema_state']}
        total = 0
        header = {}
        for key, item in merged.items():
            storage = item['storage']
            assert storage['dtype'] == 'FloatStorage' and item['offset'] == 0
            assert math.prod(item['shape']) == storage['size']
            stride = 1
            for dimension, actual in zip(reversed(item['shape']), reversed(item['stride'])):
                assert actual == stride
                stride *= dimension
            size = storage['size'] * 4
            member = archive.getinfo(prefix + 'data/' + storage['key'])
            assert member.file_size == size
            header[key] = {'dtype': 'F32', 'shape': item['shape'], 'data_offsets': [total, total+size]}
            total += size
        assert total < 1_600_000_000
        assert shutil.disk_usage(args.output.parent).free > total + 3_000_000_000
        encoded = json.dumps(header, separators=(',', ':')).encode()
        encoded += b' ' * (-len(encoded) % 8)
        partial = args.output.with_suffix('.partial')
        rows = []
        members = sorted([(archive.getinfo(prefix + 'data/' + item['storage']['key']), key)
                          for key, item in merged.items()], key=lambda pair: pair[0].header_offset)
        groups = []
        for member, key in members:
            # Include up to 512 bytes for the ZIP local header and alignment.
            begin, end = member.header_offset, member.header_offset + 512 + member.file_size
            if groups and begin - groups[-1]['end'] <= 4096 and end - groups[-1]['begin'] < 32 * 1024**2:
                groups[-1]['end'] = max(groups[-1]['end'], end)
                groups[-1]['members'].append((member, key))
            else:
                groups.append({'begin': begin, 'end': end, 'members': [(member, key)]})
        assert sum(group['end'] - group['begin'] for group in groups) + remote.transferred < remote.budget
        print('Inference bytes', total, 'tensors', len(merged), flush=True)
        with partial.open('xb') as target:
            target.write(struct.pack('<Q', len(encoded)))
            target.write(encoded)
            target.truncate(8 + len(encoded) + total)
            for index, group in enumerate(groups):
                remote.seek(group['begin'])
                blob = remote.read(group['end'] - group['begin'])
                for member, key in group['members']:
                    position = member.header_offset - group['begin']
                    fields = struct.unpack_from('<4s5H3I2H', blob, position)
                    assert fields[0] == b'PK\x03\x04' and fields[3] == 0
                    start = position + 30 + fields[-2] + fields[-1]
                    data = blob[start:start + member.file_size]
                    assert len(data) == member.file_size and zlib.crc32(data) == member.CRC
                    target.seek(8 + len(encoded) + header[key]['data_offsets'][0])
                    target.write(data)
                    rows.append({'name': key, 'zip_member': member.filename, 'sha256': hashlib.sha256(data).hexdigest(),
                                 'source': 'ema_state' if key in state['ema_state'] else 'model_buffer'})
                print('groups', index+1, '/', len(groups), 'tensors', len(rows), 'transferred', remote.transferred, flush=True)
        partial.rename(args.output)
    digest = hashlib.file_digest(args.output.open('rb'), 'sha256').hexdigest()
    args.output.with_suffix('.receipt.json').write_text(json.dumps({'source_url': args.url,
        'source_bytes': remote.size, 'output_bytes': args.output.stat().st_size,
        'transfer_bytes': remote.transferred, 'sha256': digest, 'tensors': rows}, indent=2))
    print('Complete', args.output, digest, flush=True)


if __name__ == '__main__':
    main()
