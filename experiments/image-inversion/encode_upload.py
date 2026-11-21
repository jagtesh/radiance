"""Encode one prepared upload for the two native Radiance inversion requests."""
import json
import sys

from codec import Codec
from native import packed
from upload import LIMIT, png_url, prepare
import base64
import io


def main():
    sys.path.insert(0, '/code/ComfyUI')
    image = prepare(sys.stdin.buffer.read(LIMIT + 1))
    png = io.BytesIO()
    image.save(png, format='PNG')
    result = {'original': png_url(png.getvalue())}
    for name in ('krea', 'qwen'):
        result[name] = base64.b64encode(packed(Codec(name).encode(image))).decode('ascii')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
