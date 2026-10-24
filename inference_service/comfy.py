"""One workflow, one private engine, one bounded queue. No routing or swapping."""
import asyncio
import base64
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import signal
import socket
import sys
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from .config import ROOT, resolve

LOG = logging.getLogger(__name__)
IMAGE_LIMIT = 32 * 1024 * 1024


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def image_type(data):
    if not 0 < len(data) <= IMAGE_LIMIT:
        raise APIError(400, "invalid_image", "Image must contain 1–32 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise APIError(400, "invalid_image", "Expected PNG, JPEG or WebP")


class Service:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.client = None
        self.ready = False
        self.closing = False
        self.pending = 0
        self.active = False
        self.lock = asyncio.Lock()
        self.base = f"http://127.0.0.1:{config['engine']['port']}"

    async def start(self, app):
        engine = self.config["engine"]
        # Refuse an occupied port rather than attaching to somebody else's engine.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", engine["port"]))
        self.client = ClientSession(timeout=ClientTimeout(total=30))
        try:
            command = resolve(engine["command"], port=0, engine_port=engine["port"])
            environment = os.environ.copy()
            environment.update(engine.get("environment", {}))
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "inference_service.engine_guard", str(os.getpid()), *command,
                cwd=engine.get("cwd", str(ROOT)), env={**environment, "PYTHONPATH": str(ROOT)},
                start_new_session=True)
            async with asyncio.timeout(engine["startup_timeout"]):
                while True:
                    if self.process.returncode is not None:
                        raise RuntimeError(f"private ComfyUI exited: {self.process.returncode}")
                    try:
                        async with self.client.get(self.base + "/system_stats") as response:
                            if response.status == 200:
                                self.ready = True
                                return
                    except ClientError:
                        pass
                    await asyncio.sleep(0.25)
        except BaseException:
            await self.stop(app)
            raise

    async def stop_engine(self):
        self.ready = False
        process = self.process
        if process is None:
            return
        # The process group belongs solely to this service, including engine workers.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), self.config["engine"]["stop_timeout"])
        except TimeoutError:
            pass
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()

    async def shutdown(self, app):
        self.closing = True
        self.ready = False
        if self.active:
            await self.abort_job()

    async def stop(self, app):
        self.closing = True
        await self.stop_engine()
        if self.client:
            await self.client.close()

    async def health(self, request):
        healthy = self.ready and not self.closing and self.process and self.process.returncode is None
        if healthy:
            try:
                async with self.client.get(self.base + "/system_stats", timeout=ClientTimeout(total=2)) as r:
                    healthy = r.status == 200
            except (ClientError, TimeoutError):
                healthy = False
        return web.json_response({"ready": bool(healthy), "model": self.config["id"],
                                  "active": self.active, "waiting": self.pending - int(self.active)},
                                 status=200 if healthy else 503)

    async def abort_job(self):
        """The engine is private, so interrupt/clear cannot cancel another model."""
        try:
            async with asyncio.timeout(self.config["queue"]["cancel_timeout"]):
                for path, body in (("/queue", {"clear": True}), ("/interrupt", {})):
                    async with self.client.post(self.base + path, json=body) as response:
                        response.raise_for_status()
                while True:
                    async with self.client.get(self.base + "/queue") as response:
                        response.raise_for_status()
                        queue = await response.json()
                    if not queue.get("queue_running") and not queue.get("queue_pending"):
                        return
                    await asyncio.sleep(0.05)
        except (ClientError, TimeoutError, ValueError):
            # Do not release admission while unobserved GPU work can continue.
            LOG.exception("private engine did not settle; stopping it")
            await self.stop_engine()

    async def parse(self, request):
        image = None
        if request.path.endswith("/edits"):
            if not request.content_type.startswith("multipart/"):
                raise APIError(415, "unsupported_media_type", "Edits require multipart/form-data")
            fields = {}
            reader = await request.multipart()
            total = 0
            async for field in reader:
                data = bytearray()
                while chunk := await field.read_chunk():
                    data.extend(chunk)
                    total += len(chunk)
                    if total > IMAGE_LIMIT + 128 * 1024:
                        raise APIError(413, "request_too_large", "Edit upload exceeds limit")
                if field.name in fields:
                    raise APIError(400, "invalid_request", "Duplicate form field")
                fields[field.name] = bytes(data)
            image = fields.pop("image", None)
            if image is None:
                raise APIError(400, "invalid_image", "Edits require one image field")
            image_type(image)
            args = {key: value.decode("utf-8") for key, value in fields.items()}
            for key in ("seed", "steps", "n"):
                if key in args:
                    args[key] = int(args[key])
        else:
            if request.content_type != "application/json":
                raise APIError(415, "unsupported_media_type", "Expected application/json")
            body = bytearray()
            async for chunk in request.content.iter_chunked(65536):
                body.extend(chunk)
                if len(body) > 128 * 1024:
                    raise APIError(413, "request_too_large", "Request exceeds 128 KiB")
            args = json.loads(body)
        if not isinstance(args, dict):
            raise APIError(400, "invalid_request", "Expected an object")
        allowed = {"model", "prompt", "n", "size", "seed", "steps", "response_format", "quality", "user"}
        if args.keys() - allowed:
            raise APIError(400, "unsupported_parameter", "Unsupported fields: " + ", ".join(sorted(args.keys() - allowed)))
        if args.get("model", self.config["id"]) != self.config["id"]:
            raise APIError(404, "model_not_found", "This service serves one model")
        if type(args.get("n", 1)) is not int or args.get("n", 1) != 1:
            raise APIError(400, "unsupported_parameter", "n must be 1")
        if args.get("response_format", "b64_json") != "b64_json":
            raise APIError(400, "unsupported_parameter", "Use b64_json; results survive model unloading")
        if args.get("quality", "auto") not in ("auto", "standard"):
            raise APIError(400, "unsupported_parameter", "quality must be auto or standard")
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 20000:
            raise APIError(400, "invalid_prompt", "prompt must contain 1–20000 characters")
        seed = args.get("seed", secrets.randbelow(2**53))
        if type(seed) is not int or not 0 <= seed < 2**53:
            raise APIError(400, "invalid_seed", "seed must be an integer in 0..2^53-1")
        spec = self.config["workflow_spec"]
        if bool(spec.get("image_targets")) != (image is not None):
            raise APIError(400, "unsupported_endpoint", "Use this model's configured generation or edit endpoint")
        graph = copy.deepcopy(self.config["workflow_graph"])
        for target in spec["prompt_targets"]:
            graph[target["node"]]["inputs"][target["input"]] = prompt
        for target in spec["seed_targets"]:
            graph[target["node"]]["inputs"][target["input"]] = seed
        size = args.get("size")
        if size not in (None, "auto"):
            if not isinstance(size, str) or size.count("x") != 1:
                raise APIError(400, "invalid_size", "size must be WIDTHxHEIGHT or auto")
            width, height = map(int, size.split("x"))
            if any(n < 16 or n > 4096 or n % 8 for n in (width, height)):
                raise APIError(400, "invalid_size", "dimensions must be multiples of 8 in 16..4096")
            target = spec.get("size_target")
            if target is None:
                raise APIError(400, "unsupported_parameter", "This workflow has no size override")
            node = graph[target["node"]]["inputs"]
            node[target["width"]], node[target["height"]] = width, height
        if "steps" in args:
            if type(args["steps"]) is not int or not 1 <= args["steps"] <= 100:
                raise APIError(400, "invalid_steps", "steps must be an integer in 1..100")
            target = spec.get("steps_target")
            if target is None:
                raise APIError(400, "unsupported_parameter", "This workflow has no steps override")
            graph[target["node"]]["inputs"][target["input"]] = args["steps"]
        return graph, seed, image

    async def execute(self, graph, seed, image):
        spec = self.config["workflow_spec"]
        if image is not None:
            from aiohttp import FormData
            mime, suffix = image_type(image)
            name = hashlib.sha256(image).hexdigest() + suffix
            form = FormData()
            form.add_field("image", image, filename=name, content_type=mime)
            form.add_field("type", "input")
            form.add_field("overwrite", "true")
            async with self.client.post(self.base + "/upload/image", data=form) as r:
                r.raise_for_status()
                uploaded = await r.json()
            if uploaded.get("name") != name or uploaded.get("subfolder", "") or uploaded.get("type") != "input":
                raise APIError(502, "invalid_upload", "Engine did not confirm image upload")
            for target in spec["image_targets"]:
                graph[target["node"]]["inputs"][target["input"]] = name
        job = str(uuid.uuid4())
        for node in graph.values():
            if node["class_type"] in ("SaveImage", "SaveImageAdvanced"):
                node["inputs"]["filename_prefix"] = f"llama-swap/{self.config['id']}/{job}"
        # Never retry this POST: a transport failure can hide an accepted job.
        async with self.client.post(self.base + "/prompt", json={"prompt": graph, "client_id": job}) as r:
            if r.status != 200:
                raise APIError(502, "workflow_rejected", (await r.text())[:2000])
            result = await r.json()
            prompt_id = result.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                raise APIError(502, "submission_unknown", "No prompt_id; submission will not be retried")
        while True:
            async with self.client.get(self.base + f"/history/{prompt_id}") as r:
                r.raise_for_status()
                history = (await r.json()).get(prompt_id)
            if history:
                status = history.get("status", {})
                if status.get("status_str") == "error" or any(
                        m[0] in ("execution_error", "execution_interrupted") for m in status.get("messages", [])):
                    raise APIError(502, "generation_failed", "Private ComfyUI workflow failed")
                if status.get("completed"):
                    break
            await asyncio.sleep(self.config.get("poll_interval", 0.25))
        entries = [image for output in spec["outputs"]
                   for image in history.get("outputs", {}).get(output, {}).get("images", [])]
        if not entries:
            raise APIError(502, "missing_output", "Completed workflow returned no image")
        item = entries[0]
        params = {k: item[k] for k in ("filename", "subfolder", "type") if k in item}
        data = bytearray()
        async with self.client.get(self.base + "/view", params=params) as r:
            r.raise_for_status()
            async for chunk in r.content.iter_chunked(65536):
                data.extend(chunk)
                if len(data) > IMAGE_LIMIT:
                    raise APIError(502, "output_too_large", "Output image exceeds 32 MiB")
        image_type(data)
        return {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(data).decode()}],
                "model": self.config["id"], "seed": seed}

    async def generate(self, request):
        if self.closing or not self.ready or self.process.returncode is not None:
            raise APIError(503, "not_ready", "Model engine is not ready")
        if self.pending >= 1 + self.config["queue"]["max_waiting"]:
            raise APIError(429, "queue_full", "Model queue is full")
        self.pending += 1
        acquired = False
        try:
            async with asyncio.timeout(self.config["queue"]["body_timeout"]):
                graph, seed, image = await self.parse(request)
            try:
                await asyncio.wait_for(self.lock.acquire(), self.config["queue"]["wait_timeout"])
                acquired = True
            except TimeoutError:
                raise APIError(429, "queue_timeout", "Model queue wait expired") from None
            if self.closing or not self.ready:
                raise APIError(503, "not_ready", "Model engine stopped while queued")
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError()
            self.active = True
            try:
                async with asyncio.timeout(self.config["queue"]["execution_timeout"]):
                    result = await self.execute(graph, seed, image)
                return web.json_response(result)
            except BaseException:
                # Hold the queue slot until cancellation settles or the engine exits.
                cleanup = asyncio.create_task(self.abort_job())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
                raise
        finally:
            if acquired:
                self.active = False
                self.lock.release()
            self.pending -= 1


@web.middleware
async def errors(request, handler):
    try:
        return await handler(request)
    except APIError as exc:
        return web.json_response({"error": {"code": exc.code, "message": exc.message}}, status=exc.status,
                                 headers={"Retry-After": "5"} if exc.status == 429 else {})
    except (ValueError, KeyError, TypeError, UnicodeError):
        return web.json_response({"error": {"code": "invalid_request", "message": "Invalid request fields"}}, status=400)
    except TimeoutError:
        return web.json_response({"error": {"code": "request_timeout", "message": "Model request timed out"}}, status=504)
    except ClientError:
        return web.json_response({"error": {"code": "engine_error", "message": "Private engine connection failed; request was not retried"}}, status=502)


SERVICE = web.AppKey("service", Service)


def create_app(config):
    service = Service(config)
    app = web.Application(client_max_size=IMAGE_LIMIT + 128 * 1024, middlewares=[errors])
    app[SERVICE] = service
    app.on_startup.append(service.start)
    app.on_shutdown.append(service.shutdown)
    app.on_cleanup.append(service.stop)
    app.router.add_get("/health", service.health)
    app.router.add_post("/v1/images/generations", service.generate)
    app.router.add_post("/v1/images/edits", service.generate)
    return app
