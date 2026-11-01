"""Mac Pro conditioning and execution-scoped VAE transport for Krea editing."""
import struct
import subprocess
import urllib.request
import weakref


def grounded_encode(wire, edit, pixels, positive, negative, *, grounding_px, encoder_url):
    encoder = edit.Krea2EditGroundedEncode()
    image = encoder._prep(pixels, grounding_px)
    records, tensors = wire.pack_images([image])
    template = encoder._template(1)
    payload = wire.pack({'prompt': template.format(positive), 'negative_prompt': template.format(negative),
        'images': records, 'keep_vision': True, 'encode_negative': True}, tensors)
    request = urllib.request.Request(encoder_url, data=payload,
        headers={'Content-Type': 'application/octet-stream'})
    with urllib.request.urlopen(request, timeout=300) as response:
        metadata, tensors = wire.unpack(response.read())
    conditioning = []
    for name in ('positive', 'negative'):
        extra = dict(metadata[name])
        for key, value in tensors.items():
            if key.startswith(name + '.') and key != name + '.cond':
                extra[key[len(name) + 1:]] = value
        conditioning.append([[tensors[name + '.cond'], extra]])
    return tuple(conditioning)


class MacVAE:
    def __init__(self, wire, config, *, stderr=None):
        self.wire = wire
        self.process = subprocess.Popen(config['vae_command'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
        self._finalizer = weakref.finalize(self, self._close_process, self.process)
        metadata, _ = self.receive()
        if not metadata.get('ready') or metadata.get('vae_sha256') != config['vae_sha256']:
            self.close()
            raise RuntimeError('Mac VAE did not confirm the expected weights')
        self.metadata = metadata

    def read_exact(self, size):
        result = bytearray()
        while len(result) < size:
            data = self.process.stdout.read(size - len(result))
            if not data:
                raise RuntimeError('Mac VAE disconnected; inspect worker logs')
            result.extend(data)
        return bytes(result)

    def receive(self):
        size, = struct.unpack('<Q', self.read_exact(8))
        if size > 256 * 1024 ** 2:
            raise ValueError('Mac VAE response exceeds 256 MiB')
        return self.wire.unpack(self.read_exact(size))

    def call(self, operation, tensor, **options):
        payload = self.wire.pack({'operation': operation, 'options': options}, {'input': tensor.detach().cpu().contiguous()})
        self.process.stdin.write(struct.pack('<Q', len(payload)) + payload)
        self.process.stdin.flush()
        metadata, tensors = self.receive()
        if metadata.get('operation') != operation:
            raise RuntimeError('Unexpected Mac VAE response')
        return tensors['output']

    def encode(self, pixels):
        return self.call('encode', pixels)

    def decode(self, samples):
        return self.call('decode', samples)

    def spacial_compression_decode(self):
        return self.metadata['spacial_compression_decode']

    def temporal_compression_decode(self):
        return self.metadata['temporal_compression_decode']

    def encode_tiled(self, pixels, **options):
        return self.call('encode_tiled', pixels, **options)

    def decode_tiled(self, samples, **options):
        return self.call('decode_tiled', samples, **options)

    @staticmethod
    def _close_process(process):
        process.stdin.close()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)

    def close(self):
        self._finalizer()
