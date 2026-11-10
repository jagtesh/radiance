"""Persistent Mac-only MLX conditioning and MPS VAE provider. No subprocess or local Radiance Python bridge.

Run with the existing Mac VAE virtualenv; retains its configured MPS/dtype backend.
Async HTTP handlers share weights and retain request-owned execution contexts.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

MAX_PAYLOAD = 256 * 1024 * 1024


def create_app(vae, encoder, identity, pack, unpack, pack_images, unpack_images, *, encoder_factory=None):
    from aiohttp import web
    import asyncio
    import copy

    def execute_inner(path, metadata, tensors):
        # Shared model weights; request-owned wrapper, tokenizer, inputs and outputs.
        # Do not clone model weights or move models between devices here.
        if path == '/vae':
            operation = metadata.get('operation')
            if operation not in ('encode', 'decode') or set(tensors) != {'input'}:
                raise ValueError('Invalid operation or tensors')
            if metadata.get('expected_vae_sha256') != identity['vae_sha256']:
                raise ValueError('VAE weight identity mismatch')
            if metadata.get('options', {}) != {}:
                raise ValueError('Unsupported options')
            started = time.perf_counter()
            output = vae.call(operation, tensors['input']).detach().cpu().contiguous()
            return pack({'operation': operation, **identity,
                         'operation_seconds': time.perf_counter() - started}, {'output': output})
        if encoder_factory is None:
            context = copy.copy(encoder)
            context.tokenizer = copy.deepcopy(encoder.tokenizer)
        else:
            context = encoder_factory(encoder)
        images = unpack_images(metadata['images'], tensors)
        if len(images) > 16:
            raise ValueError('At most 16 references')
        images = context.encode_images(images)
        outputs, result = {}, {}
        if path == '/images':
            records, outputs = pack_images(images)
            result['images'] = records
        else:
            prompts = [('positive', metadata['prompt'])]
            if metadata['encode_negative']:
                prompts.append(('negative', metadata['negative_prompt']))
            for name, prompt in prompts:
                extra, encoded = context.encode(prompt, images, keep_vision=metadata['keep_vision'])
                result[name] = extra
                outputs.update({name + '.' + key: value.contiguous() for key, value in encoded.items()})
        return pack(result, outputs)

    def execute(path, metadata, tensors):
        # Grad mode is thread-local; configuring it in startup is insufficient.
        import torch
        with torch.inference_mode():
            if path != '/vae' and encoder_factory is not None:
                import mlx.core as mx
                stream = mx.new_stream(mx.gpu)
                with mx.stream(stream):
                    result = execute_inner(path, metadata, tensors)
                    mx.synchronize(stream)
                    return result
            return execute_inner(path, metadata, tensors)

    async def health(request):
        return web.json_response({'status': 'ok', **identity})

    async def operation(request):
        if request.content_type != 'application/octet-stream':
            raise web.HTTPUnsupportedMediaType()
        payload = await request.read()
        if len(payload) < 16:
            raise web.HTTPBadRequest(text='Invalid payload length')
        try:
            metadata, tensors = unpack(payload)
        except Exception:
            raise web.HTTPBadRequest(text='Invalid tensor payload')
        # No application semaphore or request-concurrency cap on the Mac.
        # Hold task ownership until execution settles, including disconnects.
        task = asyncio.create_task(asyncio.to_thread(execute, request.path, metadata, tensors))
        request.app['inflight'].add(task)
        def settled(done):
            request.app['inflight'].discard(done)
            if not done.cancelled():
                done.exception()  # Retrieve abandoned failures without leaking request data.
        task.add_done_callback(settled)
        try:
            body = await asyncio.shield(task)
        except ValueError:
            raise web.HTTPBadRequest(text='Invalid provider request')
        except Exception:
            logging.exception('Auxiliary model operation failed')
            raise web.HTTPInternalServerError(text='Auxiliary model operation failed')
        if len(body) > MAX_PAYLOAD:
            raise web.HTTPRequestEntityTooLarge(max_size=MAX_PAYLOAD, actual_size=len(body))
        return web.Response(body=body, content_type='application/octet-stream')

    async def drain(app):
        if app['inflight']:
            await asyncio.gather(*tuple(app['inflight']), return_exceptions=True)

    app = web.Application(client_max_size=MAX_PAYLOAD)
    app['inflight'] = set()
    app.router.add_get('/health', health)
    for path in ('/encode', '/images', '/vae'):
        app.router.add_post(path, operation)
    app.on_shutdown.append(drain)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.home() / 'code/qwen-remote-encoder')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8203)
    parser.add_argument('--model', default='qwen_image_2.1_vae_bf16.safetensors')
    settings = parser.parse_args()
    root = settings.root
    runtime = json.loads((root / 'vae-runtime.json').read_text())[settings.model]
    sys.path[:0] = [str(root), str(root / 'runtime')]
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = [sys.argv[0], '--disable-dynamic-vram']
    import torch
    import comfy.sd
    import comfy.utils
    from wire import pack, unpack, pack_images, unpack_images
    from mlx_encoder import Encoder
    encoder_config = json.loads((root / 'mlx-encoders.json').read_text())['qwen_image']
    encoder = Encoder('qwen_image', encoder_config)
    torch.set_grad_enabled(False)
    model = root / 'models' / settings.model
    dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[runtime['dtype']]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(model)),
                       device=torch.device(runtime['device']), dtype=dtype)
    with model.open('rb') as stream:
        fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()
    identity = {'vae_sha256': fingerprint, 'device': str(vae.device), 'dtype': str(vae.vae_dtype),
                'encoder': encoder_config['model_path'], 'encoder_backend': 'mlx-gpu',
                'spacial_compression_decode': vae.spacial_compression_decode(),
                'temporal_compression_decode': vae.temporal_compression_decode()}
    from aiohttp import web
    import mlx.core as mx
    from qwen_request_runtime import ResidentVae, encoder_context
    encoder.model.eval()
    resident_vae = ResidentVae(vae)
    app = create_app(resident_vae, encoder, identity, pack, unpack, pack_images, unpack_images,
                     encoder_factory=lambda value: encoder_context(value, mx))
    print(json.dumps({'event': 'ready', **identity}), flush=True)
    web.run_app(app, host=settings.host, port=settings.port)



if __name__ == '__main__':
    main()
