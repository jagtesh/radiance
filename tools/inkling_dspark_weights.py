#!/usr/bin/env python3
"""Add the released Inkling DSpark weights to a native M2XFP4 target archive.

Usage: python3 tools/inkling_dspark_weights.py target.rad mtp.safetensors output.rad
The output includes both the target and the BF16 drafter. Fold the recurrent
output projection in FP64 against the exact target vocabulary stored in RAD.
"""
import argparse
import json
import mmap
import os
import struct
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from rad_pack_m2xfp4 import RadFile


def as_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def as_bf16(values):
    words = values.astype(np.float32).view(np.uint32)
    return ((words + 0x7fff + ((words >> 16) & 1)) >> 16).astype('<u2')


def fold(target, mtp, destination):
    archive = RadFile(target)
    try:
        entry = next(e for e in (archive.entry(i) for i in range(archive.dir_count))
                     if e['name'] == 'model.llm.unembed.weight')
        encoding = archive.encoding(entry['enc'])
        if (encoding['scheme'] != 'plain' or len(encoding['planes']) != 1 or
                encoding['planes'][0]['dtype'] != 3):
            raise ValueError('Inkling requires a plain BF16 target output table')
        vocab, hidden = entry['shape']
        offset, length = archive.plane(entry, 0)
        if (vocab, hidden) != (200058, 2304) or length != 2 * vocab * hidden:
            raise ValueError('unexpected Inkling 2 Mini target vocabulary or width')
        with open(mtp, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            size, = struct.unpack_from('<Q', mm)
            directory = json.loads(mm[8:8 + size])

            def weight(name, shape):
                t = directory[name]
                if t['dtype'] != 'BF16' or t['shape'] != list(shape):
                    raise ValueError(f'{name} must be BF16 {shape}')
                a, b = t['data_offsets']
                if b - a != 2 * np.prod(shape):
                    raise ValueError(f'{name} has inconsistent offsets')
                return as_float(np.ndarray(shape, '<u2', mm, 8 + size + a))

            rank = directory['markov_head.hidden_out.weight']['shape'][1]
            if rank != 256:
                raise ValueError('the Inkling 2 Mini recurrent head must have rank 256')
            projection = weight('markov_head.hidden_out.weight', (hidden, rank))
            bias = weight('markov_head.hidden_out.bias', (hidden,))
            matrix = np.column_stack((projection, bias)).astype(np.float64)
            table = np.ndarray((vocab, hidden), '<u2', archive.mm, offset)
            weights = np.empty((vocab, rank), '<u2')
            biases = np.empty((vocab,), '<u2')
            for start in range(0, vocab, 1024):
                rows = slice(start, start + 1024)
                result = as_bf16(as_float(table[rows]).astype(np.float64) @ matrix)
                weights[rows], biases[rows] = result[:, :-1], result[:, -1]
            del table
        tensors = {'markov_head.fold.weight': weights, 'markov_head.fold.bias': biases}
        header = {}
        length = 0
        for name, tensor in tensors.items():
            header[name] = dict(dtype='BF16', shape=list(tensor.shape),
                                data_offsets=[length, length + tensor.nbytes])
            length += tensor.nbytes
        encoded = json.dumps(header).encode()
        encoded += b' ' * (-len(encoded) % 8)
        with open(destination, 'xb') as out:
            out.write(struct.pack('<Q', len(encoded)))
            out.write(encoded)
            for tensor in tensors.values():
                tensor.tofile(out)
    finally:
        archive.close()


def package(target, mtp, destination, rad_add):
    if destination.exists():
        raise FileExistsError(destination)
    # Keep the existing target usable throughout the append. A hard link
    # publishes the completed archive without overwriting a concurrent build.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        private = Path(tmp, 'model.rad')
        derived = Path(tmp, 'fold.safetensors')
        fold(target, mtp, derived)
        subprocess.run(['cp', '--reflink=auto', '--sparse=always', '--', target, private], check=True)
        subprocess.run([rad_add, private, '--add', mtp, '--add', derived,
                        '--set', 'inkling.drafter=rnn_hidden'], check=True)
        os.link(private, destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('target', 'mtp', 'destination'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--rad-add', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'build/bin/rad-add')
    args = parser.parse_args()
    package(args.target, args.mtp, args.destination, args.rad_add)
