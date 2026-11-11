"""Durable MCP request tracking and HTTP translation; the backend owns inference queues."""
import asyncio
import base64
import hashlib
import json
import os
import secrets
import uuid
from pathlib import Path

import httpx

from .inputs import ARTIFACT, comfy_reference, decode_image, image_type, upload_name

ACTIVE = {'created', 'submitting', 'queued', 'running', 'pending'}
MAX_SEED = 2**53 - 1


def atomic_json(path, state):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(state, indent=2) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class Runner:
    def __init__(self, settings, registry, api_key, *, client=None):
        self.settings, self.registry = settings, registry
        self.runs_dir = Path(settings['artifacts_dir'])
        self.requests = self.runs_dir / '_mcp_adapter_requests'
        self.requests.mkdir(parents=True, exist_ok=True)
        self.client = client or httpx.AsyncClient(base_url=settings['router_url'],
            headers={'Authorization': 'Bearer ' + api_key},
            timeout=httpx.Timeout(settings['request_timeout'], connect=10), trust_env=False)
        self.tasks = {}
        self.lock = asyncio.Lock()
        self.recovered = set()

    def path(self, job):
        try:
            if str(uuid.UUID(job)) != job: raise ValueError()
        except (ValueError, AttributeError):
            raise ValueError('generation_id must be a returned UUID') from None
        return self.runs_dir / job / 'result.json'

    def read(self, job):
        p = self.path(job)
        if not p.exists(): raise ValueError('Unknown generation_id')
        state = json.loads(p.read_text())
        if state['status'] in ACTIVE and job not in self.tasks:
            state.update(status='submission_unknown', error='Adapter/legacy service stopped before completion. Not resubmitted; inspect backend state before retrying.')
            atomic_json(p, state)
        return state

    def input_bytes(self, value):
        if ARTIFACT.fullmatch(value):
            root, relative = self.runs_dir, value
        elif value.startswith('_uploads/'):
            root, relative = self.runs_dir / '_uploads', value[len('_uploads/'):]
        else:
            ref = comfy_reference(value)
            root = Path(self.settings['image_directories'][ref['type']])
            relative = str(Path(ref['subfolder']) / ref['filename'])
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError('Image reference is not an uploaded, existing input or generated artifact')
        if path.stat().st_size > 32 * 1024 * 1024: raise ValueError('Input exceeds 32 MiB')
        data = path.read_bytes()
        image_type(data)
        return data

    async def upload_bytes(self, data):
        image_type(data)
        folder = self.runs_dir / '_uploads'
        folder.mkdir(exist_ok=True)
        name = upload_name(data)
        path = folder / name
        if not path.exists():
            temp = folder / (name + '.' + secrets.token_hex(8) + '.tmp')
            temp.write_bytes(data)
            temp.replace(path)
        return '_uploads/' + name

    async def upload_image(self, encoded):
        data = decode_image(encoded)
        return {'image': await self.upload_bytes(data), 'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(), 'mime_type': image_type(data)[0]}

    async def generate(self, prompt, blueprint=None, seed=None, request_id=None, wait_seconds=180,
                       *, size=None, steps=None, image=None, parameters=None):
        name = self.registry.resolve(blueprint or self.registry.default_blueprint)
        bp = self.registry.blueprints[name]
        if not isinstance(prompt, str): raise ValueError('prompt must be text')
        if seed is not None and (type(seed) is not int or not 0 <= seed <= MAX_SEED): raise ValueError('Invalid seed')
        if steps is not None and (type(steps) is not int or not 1 <= steps <= 100): raise ValueError('Invalid steps')
        if request_id is not None and (not isinstance(request_id, str) or not 1 <= len(request_id) <= 256): raise ValueError('Invalid request_id')
        if bp.capability.startswith('image-') != (image is not None): raise ValueError('Selected workflow image-input requirement does not match request')
        # Hash source bytes into retry identity: changing an input must not reuse an old request.
        data = None
        if image is not None:
            references = [image] if isinstance(image, str) else image
            if (not isinstance(references, list) or not references or
                    any(not isinstance(ref, str) for ref in references)):
                raise ValueError('image must be a filename or an ordered list of filenames')
            if len(references) > bp.max_reference_images:
                raise ValueError(f'{name} supports at most {bp.max_reference_images} reference images')
            inputs = [await asyncio.to_thread(self.input_bytes, ref) for ref in references]
            data = inputs[0] if len(inputs) == 1 else inputs
        if not set(parameters or {}) <= {'darkbrush', 'expand_prompt', 'yaw', 'elevation', 'distance', 'seconds', 'fps', 'lora_profile'}:
            raise ValueError('Unsupported workflow parameters')
        if 'lora_profile' in (parameters or {}):
            selected = parameters['lora_profile']
            if not isinstance(selected, str) or selected not in bp.lora_profiles:
                raise ValueError('Unknown or unsupported lora_profile; call list_capabilities for available profiles')
        identity = {'prompt': prompt, 'blueprint': name, 'seed': seed, 'size': size,
                    'steps': steps, 'parameters': parameters or {},
                    'image_sha256': ([hashlib.sha256(item).hexdigest() for item in data]
                        if isinstance(data, list) else hashlib.sha256(data).hexdigest() if data else None)}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        async with self.lock:
            index = self.requests / (hashlib.sha256(request_id.encode()).hexdigest() + '.json') if request_id else None
            if index and index.exists():
                previous = json.loads(index.read_text())
                if previous['identity'] != digest: raise ValueError('request_id already used for different arguments')
                job = previous['generation_id']
            else:
                if len(self.tasks) >= self.settings['max_active_jobs']: raise ValueError('Too many active MCP jobs; recover existing jobs or retry later')
                job = str(uuid.uuid4())
                folder = self.runs_dir / job
                folder.mkdir()
                state = {'generation_id': job, 'status': 'pending', 'blueprint': name,
                         'prompt': prompt, 'seed': seed if seed is not None else secrets.randbelow(MAX_SEED + 1),
                         'request_id': request_id, 'artifacts': [], 'recipe': job + '/request.json',
                         'backend': 'llama-swap'}
                if bp.lora_profiles:
                    state['lora_profile'] = (parameters or {}).get('lora_profile',
                        'darkbrush' if name == 'spaceship' and (parameters or {}).get('darkbrush') else bp.default_lora_profile)
                state['seeds'] = {'workflow': state['seed']}
                atomic_json(folder / 'request.json', {**identity, 'seed': state['seed'], 'backend': 'llama-swap',
                    'lora_profile': state.get('lora_profile'),
                    'note': 'HTTP request record; inference runs in the selected native backend.'})
                atomic_json(self.path(job), state)
                if index: atomic_json(index, {'identity': digest, 'generation_id': job})
                task = asyncio.create_task(self.execute(state, data, size, steps, parameters or {}))
                self.tasks[job] = task
                task.add_done_callback(lambda done, job=job: self.tasks.pop(job, None))
        return await self.get_generation(job, wait_seconds=wait_seconds)

    async def get_generation(self, job, wait_seconds=180):
        task = self.tasks.get(job)
        if task:
            try:
                await asyncio.wait_for(asyncio.shield(task), wait_seconds)
            except TimeoutError: pass
        return self.read(job)

    async def execute(self, state, image, size, steps, parameters):
        name, job = state['blueprint'], state['generation_id']
        body = {'model': name, 'prompt': state['prompt'], 'seed': state['seed']}
        if size: body['size'] = f'{size[0]}x{size[1]}'
        if steps is not None: body['steps'] = steps
        body.update(parameters)
        video = 'video' in self.registry.blueprints[name].capability
        endpoint = f'/upstream/{name}/v1/videos' if video else '/v1/images/edits' if image else '/v1/images/generations'
        try:
            if image:
                fields = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in body.items()}
                references = image if isinstance(image, list) else [image]
                files = []
                for index, data in enumerate(references):
                    mime, ext = image_type(data)
                    files.append(('image[]' if isinstance(image, list) else 'image',
                                  (f'input-{index}' + ext, data, mime)))
                request = self.client.build_request('POST', endpoint, data=fields, files=files)
            else:
                request = self.client.build_request('POST', endpoint, json=body)
            response = await self.client.send(request, stream=True)
            try:
                chunks = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(chunks) + len(chunk) > self.settings['max_response_bytes']:
                        raise ValueError('Backend media response exceeds configured maximum')
                    chunks.extend(chunk)
                response.raise_for_status()
                result = json.loads(chunks)
            finally:
                await response.aclose()
            artifacts = []
            for i, item in enumerate(result['data']):
                content = base64.b64decode(item['b64_json'], validate=True)
                if video:
                    if content[4:8] != b'ftyp': raise ValueError('Backend did not return an MP4')
                    mime, ext, prefix = 'video/mp4', '.mp4', 'video'
                else:
                    mime, ext = image_type(content)
                    prefix = 'image'
                relative = f'{job}/{prefix}-{i:03d}{ext}'
                (self.runs_dir / relative).write_bytes(content)
                artifacts.append({'path': relative, 'mime_type': mime, 'bytes': len(content)})
            if not artifacts: raise ValueError('Backend returned no media')
            state.update(status='completed', artifacts=artifacts)
        except httpx.HTTPStatusError as exc:
            message = ''
            try:
                detail = json.loads(chunks).get('error', {})
                if isinstance(detail, dict): message = str(detail.get('message', ''))[:1024]
            except (ValueError, AttributeError): pass
            state.update(status='failed', error=f'Inference API returned HTTP {exc.response.status_code}: {message}; no automatic retry')
            if exc.response.headers.get('Retry-After'):
                state['retry_after'] = exc.response.headers['Retry-After']
        except (httpx.HTTPError, asyncio.CancelledError):
            state.update(status='submission_unknown', error='Inference connection interrupted; not resubmitted automatically')
        except (ValueError, KeyError, OSError, TypeError):
            state.update(status='failed', error='Invalid or unavailable inference result; inspect adapter/backend logs')
        finally:
            atomic_json(self.path(job), state)

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks: task.cancel()
        if tasks: await asyncio.gather(*tasks, return_exceptions=True)
        await self.client.aclose()
