import asyncio
import base64
import json
import os
import sys
import unittest
import importlib
import subprocess
from unittest.mock import patch

from aiohttp import ClientSession, FormData
from aiohttp.test_utils import TestClient, TestServer

from inference_service.config import ROOT, load
from inference_service.pytorch import SERVICE, create_app
from inference_service.workflows.kreation import parse_request
from inference_service.common import APIError


class RequestTests(unittest.TestCase):
    def test_defaults_and_explicit_override_limits(self):
        result = parse_request({"prompt": "cup", "seed": 42}, "kreation")
        self.assertEqual((result.width, result.height, result.steps), (768, 768, 8))
        for extra in ({"loras": []}, {"model": "other"}, {"size": "1536x1536"},
                      {"steps": True}, {"seed": -1}, {"workflow": {}}, {"n": 2}):
            with self.subTest(extra=extra), self.assertRaises(APIError):
                parse_request({"prompt": "cup", **extra}, "kreation")

    def test_every_python_profile_imports_without_gpu_libraries(self):
        modules = []
        for path in (ROOT / "deploy/llama-swap/profiles").glob("pytorch-*.json"):
            config = load(path)
            module = importlib.import_module(config["workflow"])
            result = module.parse_request({"prompt": "test", "seed": 42}, config["id"])
            self.assertEqual(result.seed, 42, path.name)
            modules.append(config["workflow"])
        subprocess.run([sys.executable, "-c",
            "import importlib,sys; [importlib.import_module(m) for m in sys.argv[1:]]; assert 'torch' not in sys.modules",
            *modules], check=True, cwd=ROOT)

    def test_kreation_adapters_match_original_graph_edges(self):
        graph = json.loads((ROOT / "deploy/llama-swap/workflows/kreation.api.json").read_text())
        node = graph["7"]["inputs"]["model"][0]
        expected = []
        while graph[node]["class_type"] == "LoraLoaderModelOnly":
            args = graph[node]["inputs"]
            expected.append((args["lora_name"], args["strength_model"]))
            node = args["model"][0]
        expected.reverse()
        calls = []
        class Engine:
            def __init__(self, worker, *, model, vae):
                self.model_name = model
            def apply_lora(self, file, strength):
                calls.append((file, strength))
        module = importlib.import_module("inference_service.workflows.kreation")
        with patch.object(module, "Krea2", Engine):
            workflow = module.Workflow({})
        self.assertEqual(calls, expected)
        self.assertEqual(workflow.engine.model_name, graph[node]["inputs"]["unet_name"])

    def test_video_and_camera_controls_are_validated(self):
        from inference_service.workflows.ltx_text_video import parse_request as video
        from inference_service.workflows.krea2_anygles import parse_request as camera
        self.assertEqual(video({"prompt": "fox"}, "video").seconds, 3)
        for body in ({"steps": 1}, {"seconds": 11}, {"fps": 30}, {"size": "640x352"}):
            with self.subTest(body=body), self.assertRaises(APIError):
                video({"prompt": "fox", **body}, "video")
        self.assertEqual(camera({}, "camera").yaw, 10)
        for body in ({"yaw": 181}, {"distance": float("nan")}, {"size": "512x512"}):
            with self.subTest(body=body), self.assertRaises(APIError):
                camera(body, "camera")


class PyTorchServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        config = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        config["worker"]["command"] = [sys.executable, str(ROOT / "tests/inference/fake_torch_worker.py")]
        config["worker"]["stop_timeout"] = 0.5
        config["queue"].update(max_waiting=1, wait_timeout=0.1, execution_timeout=2)
        self.app = create_app(config)
        self.client = TestClient(TestServer(self.app, handler_cancellation=True))
        await self.client.start_server()
        self.service = self.app[SERVICE]

    async def asyncTearDown(self):
        await self.client.close()

    async def post(self, prompt="cup", **extra):
        return await self.client.post("/v1/images/generations", json={"model": "kreation", "prompt": prompt, **extra})

    async def wait_active(self):
        async with asyncio.timeout(3):
            while not self.service.active:
                await asyncio.sleep(0.01)

    async def test_persistent_worker_and_request_defaults(self):
        pid = self.service.process.pid
        for _ in range(2):
            response = await self.post(seed=42)
            self.assertEqual(response.status, 200)
            body = await response.json()
            payload = base64.b64decode(body["data"][0]["b64_json"])[8:]
            self.assertEqual(json.loads(payload)["steps"], 8)
            self.assertEqual(self.service.process.pid, pid)

    async def test_timeout_kills_worker_before_releasing_queue(self):
        self.service.config["queue"]["execution_timeout"] = 0.1
        response = await self.post("hold")
        self.assertEqual(response.status, 504)
        self.assertIsNotNone(self.service.process.returncode)
        self.assertEqual(self.service.pending, 0)
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.assertEqual((await self.post()).status, 503)

    async def test_queue_capacity_and_expiry(self):
        task = asyncio.create_task(self.post("hold"))
        await self.wait_active()
        queued = asyncio.create_task(self.post())
        async with asyncio.timeout(2):
            while self.service.pending < 2:
                await asyncio.sleep(0.005)
        self.assertEqual((await self.post()).status, 429)
        self.assertEqual((await queued).status, 429)
        await self.service.abort_job()
        self.assertEqual((await task).status, 502)

    async def test_crash_and_bad_protocol_fail_closed(self):
        response = await self.post("bad-protocol")
        self.assertEqual(response.status, 502)
        self.assertIsNotNone(self.service.process.returncode)
        self.assertEqual((await self.post()).status, 503)

    async def test_disconnect_kills_worker(self):
        session = ClientSession()
        task = asyncio.create_task(session.post(self.client.make_url("/v1/images/generations"),
                                               json={"model": "kreation", "prompt": "hold"}))
        await self.wait_active()
        await session.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        async with asyncio.timeout(3):
            while self.service.pending:
                await asyncio.sleep(0.01)
        self.assertIsNotNone(self.service.process.returncode)

    async def test_worker_exit_health_and_cleanup(self):
        self.assertEqual((await self.post("crash")).status, 502)
        self.assertEqual((await self.client.get("/health")).status, 503)
        pid = self.service.process.pid
        await self.client.close()
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_edit_upload_uses_private_pipe_and_correct_endpoint(self):
        self.service.workflow = importlib.import_module("inference_service.workflows.qwen_edit")
        self.assertEqual((await self.post()).status, 400)
        form = FormData()
        form.add_field("model", "kreation")
        form.add_field("prompt", "Change the color")
        image = b"\x89PNG\r\n\x1a\nfixture"
        form.add_field("image", image, filename="fixture.png", content_type="image/png")
        response = await self.client.post("/v1/images/edits", data=form)
        self.assertEqual(response.status, 200)
        result = await response.json()
        echoed = json.loads(base64.b64decode(result["data"][0]["b64_json"])[8:])
        self.assertEqual(base64.b64decode(echoed["image_b64"]), image)
