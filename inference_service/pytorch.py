"""Thin workflow API. The private worker owns inference; llama-swap owns residency."""
import asyncio
from dataclasses import asdict
import importlib
import json
import os
import signal
import sys
import time

from aiohttp import web

from .common import APIError, QueuedService, errors
from .config import ROOT, resolve

MAX_RESULT = 48 * 1024 * 1024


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

    async def receive(self):
        try:
            line = await self.process.stdout.readline()
            if not line:
                raise APIError(502, "worker_exited", "Inference worker exited")
            result = json.loads(line)
        except (ValueError, OSError) as exc:
            raise APIError(502, "worker_protocol", "Invalid inference worker response") from exc
        if not isinstance(result, dict) or "error" in result:
            raise APIError(502, "generation_failed", "Inference failed; inspect service logs")
        return result

    async def start(self, app):
        worker = self.config["worker"]
        command = resolve(worker["command"], port=0, config_path=self.config["config_path"])
        environment = {**os.environ, **worker.get("environment", {}), "PYTHONPATH": str(ROOT)}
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
        except BaseException:
            await self.stop_engine()
            raise

    async def stop_engine(self):
        self.ready = False
        async with self.stop_lock:
            if self.process is None:
                return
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

    async def health(self, request):
        healthy = self.ready and not self.closing and self.process and self.process.returncode is None
        return web.json_response({"ready": bool(healthy), "model": self.config["id"],
                                  "active": self.active, "waiting": self.pending - int(self.active)},
                                 status=200 if healthy else 503)

    async def models(self, request):
        return web.json_response({"object": "list", "data": [
            {"id": self.config["id"], "object": "model", "owned_by": "radiance"}]})

    async def parse(self, request):
        if request.content_type != "application/json":
            raise APIError(415, "unsupported_media_type", "Expected application/json")
        raw = bytearray()
        async for chunk in request.content.iter_chunked(65536):
            raw.extend(chunk)
            if len(raw) > 128 * 1024:
                raise APIError(413, "request_too_large", "Request exceeds 128 KiB")
        options = self.workflow.parse_request(json.loads(raw), self.config["id"])
        return options, options.seed, None

    async def execute(self, options, seed, image):
        try:
            self.process.stdin.write((json.dumps(asdict(options)) + "\n").encode())
            await self.process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            raise APIError(502, "worker_exited", "Inference worker exited") from None
        result = await self.receive()
        if not isinstance(result.get("b64_json"), str) or not result["b64_json"]:
            raise APIError(502, "missing_output", "Inference returned no image")
        return {"created": int(time.time()), "data": [{"b64_json": result["b64_json"]}],
                "model": self.config["id"], "seed": seed}


SERVICE = web.AppKey("pytorch_service", Service)


def create_app(config):
    service = Service(config)
    app = web.Application(client_max_size=128 * 1024, middlewares=[errors])
    app[SERVICE] = service
    app.on_startup.append(service.start)
    app.on_shutdown.append(service.shutdown)
    app.on_cleanup.append(service.stop)
    app.router.add_get("/health", service.health)
    app.router.add_get("/v1/models", service.models)
    app.router.add_post("/v1/images/generations", service.generate)
    return app
