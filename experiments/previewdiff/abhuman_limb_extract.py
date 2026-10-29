"""Fetch six annotated leg/foot validation examples with a 32 MiB budget."""
import hashlib
import json
from pathlib import Path
import struct
import zipfile
import zlib
from hadm_checkpoint_inspect import RemoteFile

ROOT = Path('build/research/critic-candidates-02')
URL = 'https://huggingface.co/datasets/Enderfga/HumanRefiner/resolve/15b408cfde8c33cf6bb5b25114206c8b78b3e571/val.zip'
out = ROOT / 'abhuman-limbs'
out.mkdir(exist_ok=True)
remote = RemoteFile(URL, budget=32 * 1024**2)
with zipfile.ZipFile(remote) as archive:
    labels = sorted((item for item in archive.infolist() if item.filename.endswith('.txt')),
                    key=lambda item: item.header_offset)
    begin = labels[0].header_offset
    end = max(item.header_offset + item.compress_size + 512 for item in labels)
    assert end - begin < 16 * 1024**2, 'Label entries are not compactly grouped'
    remote.seek(begin)
    blob = remote.read(end - begin)
    selected, counts = [], {6: 0, 7: 0}
    for item in labels:
        position = item.header_offset - begin
        fields = struct.unpack_from('<4s5H3I2H', blob, position)
        start = position + 30 + fields[-2] + fields[-1]
        compressed = blob[start:start + item.compress_size]
        assert fields[3] in (0, 8)
        data = compressed if fields[3] == 0 else zlib.decompress(compressed, -15)
        assert len(data) == item.file_size and zlib.crc32(data) == item.CRC
        text = data.decode()
        classes = {int(line.split()[0]) for line in text.splitlines() if line.strip()}
        requested = [key for key in counts if key in classes and counts[key] < 3]
        if not requested:
            continue
        key = requested[0]
        stem = Path(item.filename).stem
        image_name = next((name for name in archive.namelist()
                           if name.startswith('val/images/') and Path(name).stem == stem), None)
        if image_name is None:
            continue
        assert archive.getinfo(image_name).file_size < 4 * 1024**2
        image = archive.read(image_name)
        destination = out / Path(image_name).name
        destination.write_bytes(image)
        selected.append({'image': destination.name, 'source': image_name, 'source_labels': text,
                         'sha256': hashlib.sha256(image).hexdigest()})
        counts[key] += 1
        print(destination.name, text, flush=True)
        if all(value >= 3 for value in counts.values()):
            break
    (out / 'source-labels.json').write_text(json.dumps({'transfer_bytes': remote.transferred,
        'label_bytes': end-begin, 'selection': 'First three class6 and class7 examples in archive order; labels require visual verification.',
        'rows': selected}, indent=2))
