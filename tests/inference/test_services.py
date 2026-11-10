import asyncio
import base64
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import unittest

from aiohttp import ClientSession, FormData
from aiohttp.test_utils import TestClient, TestServer

from inference_service.comfy import SERVICE, create_app
from inference_service.config import ROOT, load


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def profile(name="test", *, edit=False):
    return {"id": name, "kind": "comfyui", "engine": {
        "port": free_port(), "cwd": str(ROOT),
        "command": [sys.executable, str(ROOT / "tests/inference/fake_comfy.py"), "--port", "{engine_port}"],
        "startup_timeout": 10, "stop_timeout": 1},
        "queue": {"max_waiting": 1, "overflow_policy": "reject", "wait_timeout": 0.2, "execution_timeout": 2,
                  "cancel_timeout": 1, "body_timeout": 1}, "poll_interval": 0.02,
        "workflow_graph": {"1": {"class_type": "Text", "inputs": {"text": ""}},
                           "2": {"class_type": "Seed", "inputs": {"seed": 0, "image": ""}},
                           "3": {"class_type": "SaveImage", "inputs": {}}},
        "workflow_spec": {"prompt_targets": [{"node": "1", "input": "text"}],
                          "seed_targets": [{"node": "2", "input": "seed"}], "outputs": ["3"],
                          "image_targets": [{"node": "2", "input": "image"}] if edit else []}}


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.config = profile()
        self.app = create_app(self.config)
        self.client = TestClient(TestServer(self.app, handler_cancellation=True))
        await self.client.start_server()
        self.service = self.app[SERVICE]
        self.engine = ClientSession()

    async def asyncTearDown(self):
        await self.client.close()
        await self.engine.close()

    async def stats(self):
        async with self.engine.get(self.service.base + "/system_stats") as response:
            return await response.json()

    async def wait_submitted(self):
        async with asyncio.timeout(3):
            while (await self.stats())["submissions"] < 1:
                await asyncio.sleep(0.01)

    async def post(self, prompt="test", **extra):
        return await self.client.post("/v1/images/generations", json={"model": "test", "prompt": prompt, **extra})

    async def test_waits_for_completion_and_returns_portable_bytes(self):
        pending = asyncio.create_task(self.post("hold", seed=42))
        await self.wait_submitted()
        await asyncio.sleep(0.05)
        self.assertFalse(pending.done())
        await self.engine.post(self.service.base + "/release")
        response = await pending
        self.assertEqual(response.status, 200)
        result = await response.json()
        self.assertEqual(result["seed"], 42)
        self.assertTrue(base64.b64decode(result["data"][0]["b64_json"]).startswith(b"\x89PNG"))

    async def test_overflow_parks_without_reading_or_submitting_and_resumes_once(self):
        self.config["queue"].update(overflow_policy="wait",wait_timeout=0)
        first=asyncio.create_task(self.post("hold"))
        await self.wait_submitted()
        second=asyncio.create_task(self.post("second"))
        third=asyncio.create_task(self.post("third"))
        async with asyncio.timeout(2):
            while self.service.pending<2 or self.service.parked<1: await asyncio.sleep(.01)
        await asyncio.sleep(.25) # Longer than the former queue expiry.
        self.assertFalse(second.done()); self.assertFalse(third.done())
        self.assertEqual((await self.stats())["submissions"],1)
        await self.engine.post(self.service.base+"/release")
        responses=await asyncio.gather(first,second,third)
        self.assertEqual([r.status for r in responses],[200]*3)
        self.assertEqual((await self.stats())["submissions"],3)
        self.assertEqual((self.service.pending,self.service.parked),(0,0))

    async def test_capacity_parked_disconnect_is_never_executed(self):
        self.config["queue"].update(overflow_policy="wait",wait_timeout=0,max_waiting=0)
        first=asyncio.create_task(self.post("hold")); await self.wait_submitted()
        session=ClientSession()
        parked=asyncio.create_task(session.post(self.client.make_url("/v1/images/generations"),json={"prompt":"gone"}))
        async with asyncio.timeout(2):
            while not self.service.parked: await asyncio.sleep(.01)
        await session.close(); parked.cancel(); await asyncio.gather(parked,return_exceptions=True)
        async with asyncio.timeout(2):
            while self.service.parked: await asyncio.sleep(.01)
        await self.engine.post(self.service.base+"/release"); self.assertEqual((await first).status,200)
        self.assertEqual((await self.stats())["submissions"],1)

    async def test_bounded_queue_and_expiry_do_not_submit(self):
        pending = asyncio.create_task(self.post("hold"))
        await self.wait_submitted()
        queued = asyncio.create_task(self.post())
        async with asyncio.timeout(2):
            while self.service.pending < 2:
                await asyncio.sleep(0.01)
        self.assertEqual((await self.post()).status, 429)
        response = await queued
        self.assertEqual(response.status, 429)
        self.assertEqual((await response.json())["error"]["code"], "queue_timeout")
        self.assertEqual((await self.stats())["submissions"], 1)
        await self.engine.post(self.service.base + "/release")
        self.assertEqual((await pending).status, 200)

    async def test_execution_timeout_interrupts_before_next_request(self):
        self.config["queue"]["execution_timeout"] = 0.1
        response = await self.post("hold")
        self.assertEqual(response.status, 504)
        self.assertEqual((await self.stats())["interrupts"], 1)
        self.assertEqual((await self.post()).status, 200)

    async def test_disconnect_interrupts_active_job(self):
        session = ClientSession()
        task = asyncio.create_task(session.post(self.client.make_url("/v1/images/generations"),
                                               json={"model": "test", "prompt": "hold"}))
        await self.wait_submitted()
        await session.close()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        async with asyncio.timeout(3):
            while self.service.pending:
                await asyncio.sleep(0.01)
        self.assertGreaterEqual((await self.stats())["interrupts"], 1)

    async def test_ambiguous_submission_is_not_retried(self):
        response = await self.post("ambiguous")
        self.assertEqual(response.status, 502)
        self.assertEqual((await self.stats())["submissions"], 1)
        self.assertEqual((await self.stats())["interrupts"], 1)

    async def test_failed_interrupt_stops_engine_instead_of_releasing_gpu_work(self):
        self.config["queue"]["execution_timeout"] = 0.1
        response = await self.post("uninterruptible")
        self.assertEqual(response.status, 504)
        self.assertIsNotNone(self.service.process.returncode)
        self.assertEqual((await self.client.get("/health")).status, 503)

    async def test_queued_disconnect_does_not_submit(self):
        first = asyncio.create_task(self.post("hold"))
        await self.wait_submitted()
        session = ClientSession()
        queued = asyncio.create_task(session.post(self.client.make_url("/v1/images/generations"),
                                                 json={"model": "test", "prompt": "queued"}))
        async with asyncio.timeout(2):
            while self.service.pending < 2:
                await asyncio.sleep(0.01)
        await session.close()
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        async with asyncio.timeout(2):
            while self.service.pending > 1:
                await asyncio.sleep(0.01)
        self.assertEqual((await self.stats())["submissions"], 1)
        await self.engine.post(self.service.base + "/release")
        self.assertEqual((await first).status, 200)

    async def test_engine_death_makes_health_fail(self):
        os.kill(self.service.process.pid, signal.SIGKILL)
        await self.service.process.wait()
        self.assertEqual((await self.client.get("/health")).status, 503)
        self.assertEqual((await self.post()).status, 503)

    async def test_rejects_wrong_model_and_unsupported_options(self):
        self.assertEqual((await self.post(response_format="url")).status, 400)
        self.assertEqual((await self.post(n=2)).status, 400)
        self.assertEqual((await self.post(unknown=True)).status, 400)
        self.assertEqual((await self.stats())["submissions"], 0)

    async def test_cleanup_reaps_private_engine(self):
        process = self.service.process
        await self.client.close()
        self.assertIsNotNone(process.returncode)


class EditTests(unittest.IsolatedAsyncioTestCase):
    async def test_multipart_edit_completes(self):
        app = create_app(profile(edit=True))
        client = TestClient(TestServer(app, handler_cancellation=True))
        await client.start_server()
        try:
            form = FormData()
            form.add_field("model", "test")
            form.add_field("prompt", "edit")
            form.add_field("image", b"\x89PNG\r\n\x1a\ninput", filename="input.png", content_type="image/png")
            response = await client.post("/v1/images/edits", data=form)
            self.assertEqual(response.status, 200, await response.text())
        finally:
            await client.close()


class ConfigTests(unittest.TestCase):
    def test_radiance_queue_must_accommodate_choice_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "radiance.json"
            path.write_text(json.dumps({"id": "test", "kind": "radiance", "command": [
                "radiance", "--max-num-seqs", "1", "--max-queued-requests", "5"]}))
            with self.assertRaisesRegex(ValueError, "max-n"):
                load(path)

    def test_all_deployed_profiles_load_and_have_distinct_engine_ports(self):
        profiles = [load(p) for p in (ROOT / "deploy/llama-swap/profiles").glob("*.json")]
        self.assertGreaterEqual(len(profiles), 7)
        ports = [p["engine"]["port"] for p in profiles if p["kind"] == "comfyui"]
        self.assertEqual(len(set(ports)), len(ports))


if __name__ == "__main__":
    unittest.main()
