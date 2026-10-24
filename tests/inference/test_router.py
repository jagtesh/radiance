"""Exercise the pinned upstream binary against real service processes and fake engines."""
import asyncio
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import tempfile
import unittest

from aiohttp import ClientError, ClientSession, ClientTimeout

from inference_service.config import ROOT
from test_services import free_port, profile


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.profiles = {name: profile(name) for name in ("first", "second")}
        models = {}
        for name, p in self.profiles.items():
            p["queue"]["execution_timeout"] = 10
            registry = self.folder / f"{name}-registry.json"
            graph = self.folder / f"{name}-graph.json"
            graph.write_text(json.dumps(p.pop("workflow_graph")))
            registry.write_text(json.dumps({"blueprints": {"mock": {
                **p.pop("workflow_spec"), "workflow": graph.name}}}))
            p["registry"], p["blueprint"] = str(registry), "mock"
            path = self.folder / f"{name}.json"
            path.write_text(json.dumps(p))
            models[name] = {"cmd": shlex.join([sys.executable, "-m", "inference_service", "--config", str(path)]) + " --port ${PORT}",
                            "useModelName": name, "checkEndpoint": "/health", "ttl": 0, "concurrencyLimit": 32}
        models["first"]["aliases"] = ["alias"]
        config = {"startPort": free_port(), "healthCheckTimeout": 15, "models": models,
                  "routing": {"router": {"use": "group", "settings": {"groups": {
                      "gpu": {"swap": True, "exclusive": True, "members": list(models)}}}}}}
        path = self.folder / "config.json"
        path.write_text(json.dumps(config))
        self.log = (self.folder / "router.log").open("wb")
        self.process = await asyncio.create_subprocess_exec(
            str(ROOT / "build/llama-swap/llama-swap"), "-config", str(path), "-listen", f"127.0.0.1:{self.port}",
            cwd=ROOT, stdout=self.log, stderr=self.log, start_new_session=True)
        self.client = ClientSession(timeout=ClientTimeout(total=30))
        async with asyncio.timeout(10):
            while True:
                if self.process.returncode is not None:
                    self.fail((self.folder / "router.log").read_text())
                try:
                    async with self.client.get(self.base + "/health") as r:
                        if r.status == 200:
                            break
                except ClientError:
                    pass
                await asyncio.sleep(0.05)

    async def asyncTearDown(self):
        self.process.terminate()
        try:
            await asyncio.wait_for(self.process.wait(), 10)
        except TimeoutError:
            os.killpg(self.process.pid, signal.SIGKILL)
            await self.process.wait()
        await self.client.close()
        self.log.close()
        self.temporary.cleanup()

    async def post(self, model="first", prompt="hello"):
        async with self.client.post(self.base + "/v1/images/generations",
                                    json={"model": model, "prompt": prompt}) as response:
            result = await response.json()
            self.assertEqual(response.status, 200, (result, (self.folder / "router.log").read_text()))
            return result

    async def engine_stats(self, name):
        async with self.client.get(f"http://127.0.0.1:{self.profiles[name]['engine']['port']}/system_stats") as r:
            return await r.json()

    async def test_catalog_alias_and_exclusive_process_replacement(self):
        async with self.client.get(self.base + "/v1/models") as response:
            models = {m["id"] for m in (await response.json())["data"]}
        self.assertIn("first", models)
        result = await self.post()
        self.assertIn("b64_json", result["data"][0])
        pid = (await self.engine_stats("first"))["pid"]
        await self.post("alias")
        self.assertEqual((await self.engine_stats("first"))["pid"], pid)
        await self.post("second")
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    async def test_switch_waits_for_generation_completion(self):
        first = asyncio.create_task(self.post("first", "hold"))
        async with asyncio.timeout(15):
            while True:
                try:
                    if (await self.engine_stats("first"))["submissions"]:
                        break
                except ClientError:
                    pass
                await asyncio.sleep(0.05)
        second = asyncio.create_task(self.post("second"))
        await asyncio.sleep(0.2)
        self.assertFalse(first.done())
        self.assertFalse(second.done())
        async with self.client.post(f"http://127.0.0.1:{self.profiles['first']['engine']['port']}/release") as response:
            self.assertEqual(response.status, 200)
        await first
        await second

    async def test_forced_service_death_kills_private_engine(self):
        await self.post()
        stats = await self.engine_stats("first")
        os.kill(stats["parent_pid"], signal.SIGKILL)
        async with asyncio.timeout(5):
            while True:
                stat = Path(f"/proc/{stats['pid']}/stat")
                if not stat.exists() or stat.read_text().split()[2] == "Z":
                    break
                await asyncio.sleep(0.05)


if __name__ == "__main__":
    unittest.main()
