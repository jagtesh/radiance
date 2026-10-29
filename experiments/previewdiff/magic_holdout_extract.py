"""Extract a small fixed selection of public held-out images, capped at 512 MiB.

Dataset annotations are source labels, not independently verified ground truth.
The resulting images must be reviewed before using them in an evaluation.
"""
import io
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path('build/research/critic-candidates-02')
IDS = {'00_150985147762', '00_150985148026', '00_150985149590',
       '00_150985165605', '00_150985168332', '00_150985188983',
       '00_150985196162', '00_150985289276', '00_150985289293',
       '00_150985302798', '00_150985306990', '00_150985310992'}


class BoundedReader(io.RawIOBase):
    def __init__(self, source, cap):
        self.source, self.remaining, self.read_bytes = source, cap, 0

    def read(self, size=-1):
        if not self.remaining:
            return b''
        size = min(self.remaining, size if size >= 0 else self.remaining)
        value = self.source.read(size)
        self.remaining -= len(value)
        self.read_bytes += len(value)
        return value


if __name__ == '__main__':
    rows = [json.loads(line) for line in (ROOT / 'magic-test-prefix.jsonl').read_text().splitlines()]
    selected = {Path(row['images']).stem: row for row in rows if Path(row['images']).stem in IDS}
    out = ROOT / 'holdout-images'
    out.mkdir(exist_ok=True)
    url = 'https://huggingface.co/datasets/wj-inf/MagicData340k/resolve/e0068e76e2e5a39ea9e8c0e99d0bc16165b10d58/images_part00.tar'
    with urllib.request.urlopen(url, timeout=90) as response:
        bounded = BoundedReader(response, 512 * 1024**2)
        saved = []
        try:
            with tarfile.open(fileobj=bounded, mode='r|') as archive:
                for index, member in enumerate(archive):
                    if index < 5:
                        print('first member', member.name, member.size, flush=True)
                    key = Path(member.name).stem
                    if member.isfile() and key in selected:
                        assert member.size < 5 * 1024**2
                        data = archive.extractfile(member).read()
                        (out / (key + '.jpg')).write_bytes(data)
                        saved.append(selected[key])
                        print('selected', key, flush=True)
                    if len(saved) == len(selected):
                        break
        except tarfile.ReadError as error:
            print('Stopped at transfer cap:', error, flush=True)
    (ROOT / 'holdout-source-labels.json').write_text(json.dumps({'transfer_bytes': bounded.read_bytes, 'rows': saved}, indent=2))
    print('Saved', len(saved), 'images; transferred', bounded.read_bytes, flush=True)
