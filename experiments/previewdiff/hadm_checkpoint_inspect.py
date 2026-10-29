"""Inspect checkpoint metadata with bounded HTTP ranges; never download weights.

This is deliberately separate from torch.load: the restricted unpickler records
tensor metadata without importing model code or allocating storage.
"""
import collections
import io
import json
import pickle
import urllib.request
import zipfile
from pathlib import Path

URL = 'https://www.dropbox.com/scl/fi/zwasvod906x1akzinnj3i/HADM-L_0249999.pth?rlkey=bqz5517tm8yt8l6ngzne4xejx&dl=1'


class RemoteFile(io.RawIOBase):
    def __init__(self, url, budget=4 * 1024**2):
        self.url, self.pos, self.transferred, self.budget = url, 0, 0, budget
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as response:
            length = response.headers.get('Content-Length')
        if length is None:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}), timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError('Server does not support bounded ranges')
                self.size = int(response.headers['Content-Range'].split('/')[-1])
                response.read(1)
        else:
            self.size = int(length)

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        size = self.size - self.pos if size < 0 else min(size, self.size - self.pos)
        if not size:
            return b''
        if self.transferred + size > self.budget:
            raise RuntimeError('Metadata transfer budget exceeded')
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos+size-1}'})
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise RuntimeError(f'Server did not honor bounded range: {response.status}')
            data = response.read(size + 1)
        if len(data) != size:
            raise RuntimeError('Range size mismatch')
        self.pos += size
        self.transferred += size
        return data


def tensor(storage, offset, shape, stride, *args):
    return {'storage': storage, 'offset': offset, 'shape': shape, 'stride': stride}


class ConfigPlaceholder:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class Metadata(pickle.Unpickler):
    def persistent_load(self, identifier):
        assert identifier[0] == 'storage'
        return {'dtype': identifier[1], 'key': identifier[2], 'location': identifier[3], 'size': identifier[4]}

    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (module, name) == ('collections', 'defaultdict'):
            return collections.defaultdict
        if module == 'torch._utils' and name in ('_rebuild_tensor_v2', '_rebuild_tensor'):
            return tensor
        if module == 'torch' and name.endswith('Storage'):
            return name
        if module.startswith('omegaconf.'):
            return ConfigPlaceholder
        if (module, name) == ('typing', 'Any'):
            return ConfigPlaceholder
        safe_builtins = {'dict': dict, 'list': list, 'set': set, 'tuple': tuple,
                         'int': int, 'long': int, 'float': float, 'str': str, 'bool': bool}
        if module in ('builtins', '__builtin__') and name in safe_builtins:
            return safe_builtins[name]
        raise pickle.UnpicklingError(f'Unsupported metadata global {module}.{name}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    remote = RemoteFile(URL)
    with zipfile.ZipFile(remote) as archive:
        member = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        state = Metadata(io.BytesIO(archive.read(member))).load()
        summary = {'keys': list(state), 'transfer_bytes': remote.transferred, 'source_bytes': remote.size,
            'sections': {k: {'type': type(v).__name__, 'count': len(v) if hasattr(v, '__len__') else None}
                         for k, v in state.items()}}
        selected = {key: value for key, value in state.items() if key in ('model', 'ema_state')}
        args.output.write_text(json.dumps({'summary': summary, 'state': selected}, indent=2))
        print(json.dumps(summary), flush=True)
