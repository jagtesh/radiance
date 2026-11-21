"""Local browser client for the two-model image inversion experiment."""
import argparse
import asyncio
import base64
import io
import logging
import sys
import tempfile
from pathlib import Path

from aiohttp import web
from PIL import Image, ImageOps, UnidentifiedImageError

from native import HERE, MODELS, Study, manager_client

SIDE = 512
LIMIT = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000


def prepare(data):
    with Image.open(io.BytesIO(data), formats=('PNG', 'JPEG', 'WEBP')) as photo:
        if photo.width * photo.height > MAX_PIXELS:
            raise ValueError('Please choose a photo under 40 megapixels.')
        upright = ImageOps.exif_transpose(photo).convert('RGBA')
        fit = ImageOps.contain(upright, (SIDE, SIDE), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (SIDE, SIDE))
        canvas.paste(fit, ((SIDE-fit.width)//2, (SIDE-fit.height)//2), fit.getchannel('A'))
        return canvas


def png_url(data):
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def reproduce(canvas, caption, client):
    with tempfile.TemporaryDirectory(prefix='radiance-inversion-') as tmp:
        study = Study(Path(tmp), client, SIDE, {k: v[1] for k, v in MODELS.items()},
                      deployed_adapters=True, caption=caption)
        original = io.BytesIO()
        canvas.save(original, format='PNG')
        images = {'original': png_url(original.getvalue())}
        for model, codec in study.codecs.items():
            stem = model + '-inverse'
            study.run(model, stem, 'invert', codec.encode(canvas))
            study.run(model, model, 'replay', study.read(stem))
            images[model] = png_url(study.path(model, '.png').read_bytes())
        return images


def application(client, port):
    app = web.Application(client_max_size=LIMIT + 64 * 1024)
    lock = asyncio.Lock()
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}

    async def index(request):
        if request.host not in hosts:
            raise web.HTTPForbidden()
        return web.FileResponse(HERE / 'upload.html', headers={'Cache-Control':'no-store'})

    async def submit(request):
        if (request.host not in hosts or request.headers.get('Origin') != 'http://' + request.host
                or request.headers.get('X-Inversion-Upload') != '1'):
            raise web.HTTPForbidden()
        if lock.locked():
            raise web.HTTPConflict(text='Another reproduction is running. Try again when it finishes.')
        async with lock:
            form = await request.post()
            photo = form.get('photo')
            caption = form.get('caption')
            if not isinstance(caption, str) or not 1 <= len(caption.strip()) <= 2000:
                raise web.HTTPBadRequest(text='Enter a caption of 1 to 2,000 characters.')
            if not isinstance(photo, web.FileField):
                raise web.HTTPBadRequest(text='Choose a PNG, JPEG or WebP photo.')
            data = photo.file.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise web.HTTPRequestEntityTooLarge(max_size=LIMIT, actual_size=len(data))
            try:
                canvas = await asyncio.to_thread(prepare, data)
            except (OSError, ValueError, Image.DecompressionBombError, UnidentifiedImageError) as e:
                raise web.HTTPBadRequest(text='Choose a readable PNG, JPEG or WebP under 40 megapixels.') from e
            try:
                images = await asyncio.to_thread(reproduce, canvas, caption.strip(), client)
            except Exception:
                logging.exception('Reconstruction failed')
                raise web.HTTPBadGateway(text='The image service could not finish. See the client terminal for details.')
            return web.json_response(images, headers={'Cache-Control':'no-store'})

    app.router.add_get('/', index)
    app.router.add_post('/reproduce', submit)
    return app


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--comfy', default='/code/ComfyUI')
    manager_client.add_arguments(parser)
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    web.run_app(application(manager_client.from_args(args), args.port), host='127.0.0.1', port=args.port,
                access_log=None)
