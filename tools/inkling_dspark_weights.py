#!/usr/bin/env python3
"""Add the released Inkling DSpark weights to a native M2XFP4 target archive.

Usage: python3 tools/inkling_dspark_weights.py target.rad mtp.safetensors output.rad
The output includes both the target and the BF16 drafter. Fold the recurrent
output projection in FP64 against the target's BF16 output table: the archive's
when it stores the table plain, else the checkpoint's (--unembed, the
safetensors shard holding model.llm.unembed.weight), since a recipe may store
the table as 8-bit codes. --consume-target appends to the target and renames
it, for a filesystem that cannot clone a 17 GB archive.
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


def safetensors(mm):
    size, = struct.unpack_from('<Q', mm)
    return size, json.loads(mm[8:8 + size])


def fold(target, mtp, destination, unembed=None):
    name = 'model.llm.unembed.weight'
    shape = (200058, 2304)
    archive = RadFile(target)
    source = source_map = None
    try:
        entry = next(e for e in (archive.entry(i) for i in range(archive.dir_count))
                     if e['name'] == name)
        encoding = archive.encoding(entry['enc'])
        vocab, hidden = entry['shape']
        if (vocab, hidden) != shape:
            raise ValueError('unexpected Inkling 2 Mini target vocabulary or width')
        if (encoding['scheme'] == 'plain' and len(encoding['planes']) == 1 and
                encoding['planes'][0]['dtype'] == 3):
            offset, length = archive.plane(entry, 0)
            if length != 2 * vocab * hidden:
                raise ValueError('unexpected Inkling 2 Mini target output table size')
            table_map, table_offset = archive.mm, offset
        elif unembed is None:
            raise ValueError('the target output table is not plain BF16: pass --unembed with '
                             'the checkpoint shard that holds ' + name)
        else:
            source = open(unembed, 'rb')
            source_map = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
            size, directory = safetensors(source_map)
            t = directory[name]
            a, b = t['data_offsets']
            # The checkpoint pads the table past the vocabulary; the target reads its first rows.
            rows, width = t['shape']
            if t['dtype'] != 'BF16' or rows < vocab or width != hidden or b - a != 2 * rows * width:
                raise ValueError(name + ' must be BF16 with at least ' + str(shape) + ' in ' +
                                 str(unembed))
            table_map, table_offset = source_map, 8 + size + a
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
            table = np.ndarray((vocab, hidden), '<u2', table_map, table_offset)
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
        if source_map is not None:
            source_map.close()
        if source is not None:
            source.close()


def package(target, mtp, destination, rad_add, unembed=None, consume=False):
    if destination.exists():
        raise FileExistsError(destination)
    if consume:
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            derived = Path(tmp, 'fold.safetensors')
            fold(target, mtp, derived, unembed)
            subprocess.run([rad_add, target, '--add', mtp, '--add', derived,
                            '--set', 'inkling.drafter=rnn_hidden'], check=True)
        os.rename(target, destination)
        return
    # Keep the existing target usable throughout the append. A hard link
    # publishes the completed archive without overwriting a concurrent build.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        private = Path(tmp, 'model.rad')
        derived = Path(tmp, 'fold.safetensors')
        fold(target, mtp, derived, unembed)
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
    parser.add_argument('--unembed', type=Path,
                        help='checkpoint shard holding model.llm.unembed.weight')
    parser.add_argument('--consume-target', action='store_true',
                        help='append to the target and rename it to the destination')
    args = parser.parse_args()
    package(args.target, args.mtp, args.destination, args.rad_add, args.unembed,
            args.consume_target)
