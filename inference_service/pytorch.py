"""Thin workflow API. The private worker owns inference; llama-swap owns residency."""
import asyncio
import base64
from dataclasses import asdict, replace
import importlib
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time

from aiohttp import web

from .common import APIError, QueuedService, errors
from .lora_profiles import resolve_profile
from .config import ROOT, resolve
from .image_requests import IMAGE_LIMIT, image_type

MAX_RESULT = 48 * 1024 * 1024
LOG = logging.getLogger(__name__)


def available_ram():
    fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) * 1024
    # Respect container and ancestor cgroup v2 limits as well as host RAM.
    group = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    base = Path("/sys/fs/cgroup")
    current = base / group.lstrip("/")
    while current.is_relative_to(base):
        limit = current / "memory.max"
        usage = current / "memory.current"
        if limit.exists() and usage.exists():
            value = limit.read_text().strip()
            if value != "max":
                available = min(available, max(0, int(value) - int(usage.read_text())))
        if current == base:
            break
        current = current.parent
    return available


def worker_exit_message(model, code):
    if code == -signal.SIGKILL:
        return (f"{model}: the inference worker was forcibly stopped (SIGKILL). "
                "The system may have run out of RAM, or the worker may have been stopped externally. "
                "Free memory or choose a smaller model; check system logs to confirm the cause.")
    return f"{model}: the inference worker stopped unexpectedly (exit code {code}); check service logs."


class Service(QueuedService):
    def __init__(self, config):
        self.config = config
        self.workflow = importlib.import_module(config["workflow"])
        self.process = None
        self.ready = False
        self.closing = False
        self.pending = 0
        self.active = False
        self.lock = asyncio.Lock()
        self.stop_lock = asyncio.Lock()
        self.load_lock = asyncio.Lock()
        self.memory_error = None
        self.lora_profile = config['worker'].get('default_lora_profile')
        self.gpu_lease = config.get('_dynamic_gpu_lease')
        self.last_gpu_peak = None
        if self.gpu_lease and self.gpu_lease.get('budget', {}).get('lora_profile'):
            self.lora_profile = self.gpu_lease['budget']['lora_profile']

    async def receive(self):
        try:
            line = await self.process.stdout.readline()
            if not line:
                code = await self.process.wait()
                LOG.error("Inference worker exited with code %s", code)
                raise APIError(502, "worker_exited", worker_exit_message(self.config["id"], code))
            result = json.loads(line)
        except (ValueError, OSError) as exc:
            raise APIError(502, "worker_protocol", "Invalid inference worker response") from exc
        if not isinstance(result, dict) or "error" in result:
            raise APIError(502, "generation_failed", "Inference failed; inspect service logs")
        return result

    async def start(self, app):
        minimum = self.config["worker"].get("minimum_available_ram_gib", 0)
        self.memory_error = None
        if minimum:
            available = available_ram() / 1024 ** 3
            if available < minimum:
                self.memory_error = APIError(503, "insufficient_memory",
                    f"{self.config['id']} was not loaded: requires at least {minimum:g} GiB available RAM, "
                    f"but only {available:.2f} GiB is available. Free memory or choose a smaller model.")
                LOG.warning(self.memory_error.message)
                return
        worker = self.config["worker"]
        command = resolve(worker["command"], port=0, config_path=self.config["config_path"])
        python_paths = [str(ROOT), *worker.get("python_paths", [])]
        environment = {**os.environ, **worker.get("environment", {}), "PYTHONPATH": os.pathsep.join(python_paths)}
        if self.gpu_lease:
            environment['RADIANCE_GPU_BUDGET_MIB'] = str(self.gpu_lease['peak_mib'])
            if self.lora_profile is not None:
                environment['RADIANCE_LORA_PROFILE'] = self.lora_profile
            tier = self.gpu_lease.get('budget', {}).get('workload_max_pixels')
            if tier:
                environment['RADIANCE_IMAGE_PIXELS'] = str(tier)
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "inference_service.engine_guard", str(os.getpid()), *command,
                cwd=worker.get("cwd", str(ROOT)), env=environment, start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=MAX_RESULT)
            async with asyncio.timeout(worker["startup_timeout"]):
                result = await self.receive()
                if result != {"ready": True}:
                    raise RuntimeError("worker did not confirm readiness")
            self.ready = True
            self.last_gpu_peak = None
            if self.gpu_lease:
                LOG.info('GPU worker ready pid=%s profile=%s reservation_mib=%s',
                         self.process.pid, self.lora_profile, self.gpu_lease['peak_mib'])
        except BaseException:
            await self.stop_engine()
            raise

    async def stop_engine(self):
        self.ready = False
        async with self.stop_lock:
            if self.process is None:
                return
            owners = None
            if self.gpu_lease:
                from .dynamic_budget import descendants
                owners = descendants(self.process.pid)
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), self.config["worker"]["stop_timeout"])
            except TimeoutError:
                pass
            finally:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await self.process.wait()
            if owners:
                # Process exit precedes some driver accounting updates. Keep the old
                # reservation until its tensor owner's private allocations disappear.
                from .gpu_budget import resident_client_memory
                device = Path(self.gpu_lease.get('device', '0000:03:00.0')).name
                deadline = time.monotonic() + 10
                while await asyncio.to_thread(resident_client_memory, device, pids=owners):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('old image worker VRAM has not been released')
                    await asyncio.sleep(0.05)
                LOG.info('GPU worker reaped pid=%s profile=%s private_vram_bytes=0; old reservation_mib=%s',
                         self.process.pid, self.lora_profile, self.gpu_lease['peak_mib'])

    async def abort_job(self):
        # Python cannot safely cancel an arbitrary GPU kernel or encoder HTTP call.
        # Kill this private tensor owner before releasing its admission slot.
        # Fail closed: a later load by llama-swap creates a new service/worker.
        await self.stop_engine()

    async def shutdown(self, app):
        self.closing = True
        await self.stop_engine()

    async def stop(self, app):
        self.closing = True
        await self.stop_engine()

    async def generate(self, request):
        if self.memory_error is not None:
            async with self.load_lock:
                if self.memory_error is not None and not self.closing:
                    await self.start(None)
            if self.memory_error is not None:
                raise self.memory_error
        return await super().generate(request)

    async def health(self, request):
        if self.memory_error is not None:
            # The API can accept requests and explain admission refusal without a worker.
            return web.json_response({"ready": False, "model": self.config["id"],
                                      "status": "insufficient_memory", "error": self.memory_error.message})
        healthy = self.ready and not self.closing and self.process and self.process.returncode is None
        return web.json_response({"ready": bool(healthy), "model": self.config["id"],
                                  "gpu_reservation": self.gpu_lease.get('budget') if self.gpu_lease else None,
                                  "last_gpu_peak": self.last_gpu_peak,
                                  "active": self.active, "waiting": self.pending - int(self.active)},
                                 status=200 if healthy else 503)

    async def models(self, request):
        return web.json_response({"object": "list", "data": [
            {"id": self.config["id"], "object": "model", "owned_by": "radiance"}]})

    async def parse(self, request):
        is_edit = getattr(self.workflow, "INPUT_KIND", None) == "image"
        is_video = getattr(self.workflow, "OUTPUT_KIND", None) == "video"
        expected = "/v1/videos" if is_video else "/v1/images/edits" if is_edit else "/v1/images/generations"
        if request.path != expected:
            raise APIError(400, "unsupported_endpoint", f"Use {expected} for this workflow")
        image = None
        if is_edit:
            if not request.content_type.startswith("multipart/"):
                raise APIError(415, "unsupported_media_type", "Image input requires multipart/form-data")
            fields = {}
            total = 0
            async for field in await request.multipart():
                if field.name in fields:
                    raise APIError(400, "invalid_request", "Duplicate form field")
                data = bytearray()
                while chunk := await field.read_chunk():
                    data.extend(chunk)
                    total += len(chunk)
                    if total > IMAGE_LIMIT + 128 * 1024:
                        raise APIError(413, "request_too_large", "Upload exceeds 32 MiB")
                fields[field.name] = bytes(data)
            image = fields.pop("image", None)
            if image is None:
                raise APIError(400, "invalid_image", "One image field is required")
            image_type(image)
            if sum(len(value) for value in fields.values()) > 128 * 1024:
                raise APIError(413, "request_too_large", "Request fields exceed 128 KiB")
            body = {key: value.decode("utf-8") for key, value in fields.items()}
            for key in ("seed", "steps", "n", "seconds", "fps"):
                if key in body:
                    body[key] = int(body[key])
            for key in ("yaw", "elevation", "distance"):
                if key in body:
                    body[key] = float(body[key])
            for key in ("darkbrush", "expand_prompt"):
                if key in body:
                    if body[key] not in ("true", "false"):
                        raise APIError(400, "invalid_request", f"{key} must be true or false")
                    body[key] = body[key] == "true"
        else:
            if request.content_type != "application/json":
                raise APIError(415, "unsupported_media_type", "Expected application/json")
            raw = bytearray()
            async for chunk in request.content.iter_chunked(65536):
                raw.extend(chunk)
                if len(raw) > 128 * 1024:
                    raise APIError(413, "request_too_large", "Request exceeds 128 KiB")
            body = json.loads(raw)
        if not isinstance(body, dict):
            raise APIError(400, "invalid_request", "Expected a JSON object")
        lora_profile = None
        if "lora_profile" in body:
            if "lora_profiles" not in self.config["worker"]:
                raise APIError(400, "unsupported_parameter", "This workflow does not support lora_profile")
            try:
                name = body.pop("lora_profile")
                lora_profile = resolve_profile(self.config["worker"]["lora_profiles"],
                    self.config["worker"]["default_lora_profile"] if name is None else name)
            except ValueError as exc:
                raise APIError(400, "invalid_lora_profile", str(exc)) from exc
        options = self.workflow.parse_request(body, self.config["id"])
        if lora_profile is not None:
            options = replace(options, lora_profile=lora_profile)
        if image is not None:
            options = replace(options, image_b64=base64.b64encode(image).decode())
        return options, options.seed, None

    async def execute(self, options, seed, image):
        selected = options.lora_profile or self.config['worker'].get('default_lora_profile')
        pixels = options.width * options.height
        current_tier = self.gpu_lease.get('budget', {}).get('workload_max_pixels') if self.gpu_lease else None
        target_tier = current_tier
        policy_changed = False
        if self.gpu_lease and self.config.get('dynamic_gpu_policy') and selected == self.lora_profile:
            from .image_budget import reservation
            policy = json.loads(Path(self.config['dynamic_gpu_policy']).read_text())
            try:
                target = reservation(policy, self.config, selected, pixels)
            except ValueError as exc:
                raise APIError(503, 'gpu_budget_unavailable', str(exc)) from exc
            target_tier = target.get('workload_max_pixels')
            policy_changed = (target['reservation_mib'] != self.gpu_lease['peak_mib'] or
                target.get('allocator_cap_mib') != self.gpu_lease.get('budget', {}).get('allocator_cap_mib'))
        if self.gpu_lease and (selected != self.lora_profile or target_tier != current_tier or policy_changed):
            # QueuedService serializes execute: no active generation is interrupted.
            # Reap the tensor owner, including cached old clones, before releasing bytes.
            await self.stop_engine()
            from .dynamic_budget import Budget
            try:
                details = await asyncio.to_thread(Budget(self.config['dynamic_gpu_policy']).switch_image,
                    self.gpu_lease['token'], self.config, selected, pixels)
            except (OSError, ValueError, RuntimeError) as exc:
                raise APIError(503, 'gpu_budget_unavailable', str(exc)) from exc
            self.gpu_lease.update(peak_mib=details['reservation_mib'], budget=details)
            self.lora_profile = selected
            await self.start(None)
        try:
            self.process.stdin.write((json.dumps(asdict(options)) + "\n").encode())
            await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            raise APIError(502, "worker_exited", worker_exit_message(self.config["id"], self.process.returncode)) from None
        result = await self.receive()
        self.last_gpu_peak = result.pop('_gpu_peak', None)
        if not isinstance(result.get("b64_json"), str) or not result["b64_json"]:
            raise APIError(502, "missing_output", "Inference returned no image")
        return {"created": int(time.time()), "data": [result],
                "model": self.config["id"], "seed": seed}


SERVICE = web.AppKey("pytorch_service", Service)


def create_app(config):
    service = Service(config)
    app = web.Application(client_max_size=IMAGE_LIMIT + 128 * 1024, middlewares=[errors])
    app[SERVICE] = service
    app.on_startup.append(service.start)
    app.on_shutdown.append(service.shutdown)
    app.on_cleanup.append(service.stop)
    app.router.add_get("/health", service.health)
    app.router.add_get("/v1/models", service.models)
    app.router.add_post("/v1/images/generations", service.generate)
    app.router.add_post("/v1/images/edits", service.generate)
    app.router.add_post("/v1/videos", service.generate)
    return app
