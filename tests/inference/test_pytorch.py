import asyncio
import base64
from dataclasses import replace
from contextlib import nullcontext
import json
import os
from pathlib import Path
import shlex
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
import importlib
import subprocess
from unittest.mock import MagicMock, patch

from aiohttp import ClientSession, FormData
from aiohttp.test_utils import TestClient, TestServer

from inference_service.config import ROOT, load
from inference_service.pytorch import SERVICE, available_ram, create_app, worker_exit_message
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

    def test_edit_size_overrides_are_honored_and_auto_remains_reference_derived(self):
        for workflow, model in (("flux2_klein","flux2"),("qwen_edit","qwen-edit"),("firered_edit","firered-edit")):
            parse=importlib.import_module("inference_service.workflows."+workflow).parse_request
            for size in ("768x512","512x768","1024x1024"):
                with self.subTest(model=model,size=size):
                    request=parse({"prompt":"combine","size":size},model)
                    self.assertEqual((request.width,request.height),tuple(map(int,size.split("x"))))
                    self.assertTrue(request.size_explicit)
            for value in (None,"auto"):
                self.assertFalse(parse({"prompt":"combine","size":value},model).size_explicit)
        from inference_service.workflows.qwen_edit import parse_request as qwen
        with self.assertRaises(APIError) as error: qwen({"prompt":"combine","size":"768x528"},"qwen-edit")
        self.assertEqual(error.exception.code,"invalid_size")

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
                self.model = "base"
            def apply_lora(self, file, strength):
                calls.append((file, strength))
        module = importlib.import_module("inference_service.workflows.kreation")
        with patch.object(module, "Krea2", Engine):
            workflow = module.Workflow(load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")["worker"])
        calls.clear()
        workflow.loras.select("skye")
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

    def test_deleted_weights_profiles_refuse_to_launch(self):
        for name in ("chroma-hd", "qwen-image-local", "qwen-edit-local"):
            path = ROOT / "deploy/llama-swap/profiles" / f"pytorch-{name}.json"
            self.assertFalse(load(path)["enabled"])
            result = subprocess.run([sys.executable, "-m", "inference_service", "--config", str(path)],
                                    capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(result.returncode, 2)
            self.assertIn("service is disabled", result.stderr)

    def test_ltx_releases_encoders_before_either_diffusion_stage(self):
        from inference_service.models.ltx2_5 import LTX2_5
        class Engine:
            def __init__(self, *args, **kwargs):
                self.released = False
                self.stages = 0
                self.nodes = SimpleNamespace(CLIPLoader=lambda: SimpleNamespace(load_clip=lambda *a: (object(),)))
            def inference_mode(self): return nullcontext()
            def encode_local(self, prompt):
                if hasattr(self, "prompt_clip"):
                    raise AssertionError("Prompt generator overlaps main encoder")
                return "conditioning"
            def condition(self, *args, **kwargs): return "positive", "negative"
            def release_text_encoders(self):
                self.released = True
                if hasattr(self, "prompt_clip"):
                    del self.prompt_clip
            expand_prompt = LTX2_5.expand_prompt
            def prepare_sampling(self):
                if not self.released:
                    raise AssertionError("Diffusion loading overlaps Gemma")
            def release_diffusion(self): self.diffusion_released = True
            def empty_video(self, *args, **kwargs): return "video"
            def empty_audio(self, *args, **kwargs): return "audio"
            def concat_av(self, *args): return "joint"
            def separate_av(self, *args): return "video", "audio"
            def sample_av(self, *args, **kwargs):
                if not self.released:
                    raise AssertionError("Gemma still resident at diffusion stage")
                self.stages += 1
                return "sampled"
            def upscale(self, *args): return "upscaled"
            def decode_tiled(self, *args, **kwargs):
                if not getattr(self, "diffusion_released", False):
                    raise AssertionError("Diffusion weights overlap video decoder")
                return "frames"
            def decode_audio(self, *args): return "waveform"
            def encode_video(self, *args, **kwargs): return {"b64_json": "fixture"}
            def prepare_image(self, *args, **kwargs): return "pixels"
            def guide_image(self, *args, **kwargs): return "guided"
        for name in ("ltx_text_video", "ltx_image_video"):
            module = importlib.import_module("inference_service.workflows." + name)
            for expansion in (False, True):
                with patch.object(module, "LTX2_5", Engine), patch.object(module, "image_tensor", lambda _: "pixels", create=True), patch("inference_service.text_generation.expand_prompt", return_value="expanded fox"):
                    workflow = module.Workflow({})
                    request = module.parse_request({"prompt": "fox", "expand_prompt": expansion}, "video")
                    result = workflow.generate(request)
                self.assertIn("b64_json", result)
                self.assertEqual(workflow.engine.stages, 2)


class LoRACompositionTests(unittest.TestCase):
    def test_stack_chains_patched_models_and_accepts_empty_stack(self):
        from inference_service.models.diffusion import Diffusion
        from inference_service.workflows.loras import apply_loras
        engine = object.__new__(Diffusion)
        engine.model = "base"
        seen = []
        def apply(model, filename, strength):
            seen.append((model, filename, strength))
            return (model + "+" + filename,)
        engine.nodes = SimpleNamespace(LoraLoaderModelOnly=lambda: SimpleNamespace(load_lora_model_only=apply))
        apply_loras(engine, [])
        self.assertEqual(engine.model, "base")
        apply_loras(engine, [{"filename": "a", "strength": -0.5}, {"filename": "b", "strength": 1.2}])
        self.assertEqual(seen, [("base", "a", -0.5), ("base+a", "b", 1.2)])
        self.assertEqual(engine.model, "base+a+b")

    def test_profile_rejects_invalid_stacks_before_worker_start(self):
        config = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        invalid = [{}, None, ["a"], [{}], [{"filename": "a"}],
                   [{"filename": "", "strength": 1}],
                   *[[{"filename": "a", "strength": value}] for value in (True, "1", float("nan"), float("inf"))]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            catalog = Path(directory) / "loras.json"
            config["worker"].update(lora_profiles_file=str(catalog), default_lora_profile="test")
            path.write_text(json.dumps(config))
            for stack in invalid:
                with self.subTest(stack=stack):
                    catalog.write_text(json.dumps({"test": stack}))
                    with self.assertRaisesRegex(ValueError, "LoRA"):
                        load(path)
            for stack in ([], [{"filename": "subfolder/a.safetensors", "strength": -1}]):
                catalog.write_text(json.dumps({"test": stack}))
                self.assertEqual(load(path)["worker"]["lora_profiles"]["test"], stack)
            config["worker"]["default_lora_profile"] = "missing"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Unknown lora_profile"):
                load(path)

    def test_switching_stacks_keeps_required_patch_and_does_not_accumulate(self):
        from inference_service.workflows.loras import LoRAStack
        engine = SimpleNamespace(model="base")
        def apply(filename, strength):
            if filename == "broken":
                raise FileNotFoundError(filename)
            engine.model += "+" + filename
        engine.apply_lora = apply
        worker = {"lora_profiles": {"base": [], "alice": [{"filename": "alice", "strength": 1}],
                    "bob": [{"filename": "bob", "strength": 0.8}],
                    "broken": [{"filename": "alice", "strength": 1}, {"filename": "broken", "strength": 1}]},
                  "default_lora_profile": "alice", "required_loras": [{"filename": "identity", "strength": 1}]}
        stack = LoRAStack(engine, worker["lora_profiles"], worker["default_lora_profile"],
                          required=worker["required_loras"])
        self.assertEqual(engine.model, "base+identity+alice")
        self.assertFalse(stack.select("alice"))
        stack.select("bob")
        self.assertEqual(engine.model, "base+identity+bob")
        with self.assertRaises(FileNotFoundError):
            stack.select("broken")
        self.assertEqual(engine.model, "base+identity+bob")
        self.assertEqual(stack.current, "bob")
        with self.assertRaises(ValueError):
            stack.select("missing")
        self.assertEqual(engine.model, "base+identity+bob")
        stack.select("base")
        self.assertEqual(engine.model, "base+identity")
        stack.select()
        self.assertEqual(engine.model, "base+identity+alice")

    def test_default_preserves_identity_position_without_double_patching(self):
        from inference_service.workflows.loras import LoRAStack
        worker = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2-edit.json")["worker"]
        engine = SimpleNamespace(model="base")
        calls = []
        engine.apply_lora = lambda filename, strength: calls.append((filename, strength))
        stack = LoRAStack(engine, worker["lora_profiles"], worker["default_lora_profile"],
                          required=worker["required_loras"])
        self.assertEqual(calls, [("PornKrea2_epoch_10.safetensors", 1.3),
            ("krea2_identity_edit_v1_2.safetensors", 1), ("realism_engine_krea2_v3.1.safetensors", 0.8)])
        calls.clear()
        stack.select("skye")
        self.assertEqual(calls[0], ("krea2_identity_edit_v1_2.safetensors", 1))
        self.assertEqual(len(calls), 4)

    def test_spaceship_style_and_explicit_profile_selection(self):
        module = importlib.import_module("inference_service.workflows.spaceship")
        engine = MagicMock()
        engine.model = "base"
        engine.decode.return_value = ["image"]
        def apply(filename, strength):
            engine.model += "+" + filename
        engine.apply_lora.side_effect = apply
        worker = {"lora_profiles": {"base": [], "darkbrush": [{"filename": "style", "strength": 0.8}],
                  "alice": [{"filename": "alice", "strength": 1}]}, "default_lora_profile": "base"}
        with patch.object(module, "Krea2", return_value=engine), patch.object(module, "png_base64", return_value="png"):
            workflow = module.Workflow(worker)
            for profile, darkbrush, expected in [(None, False, "base"), (None, True, "base+style"),
                                                ("alice", True, "base+alice"), (None, False, "base")]:
                request = module.Request("test", 1, 512, 512, 8, lora_profile=profile, darkbrush=darkbrush)
                workflow.generate(request)
                self.assertEqual(engine.model, expected)

    def test_anygles_reapplies_control_after_switching_character_stack(self):
        for name in ("krea2_anygles", "krea2_anygles_loras"):
            module = importlib.import_module("inference_service.workflows." + name)
            parent = importlib.import_module("inference_service.workflows.krea2_anygles")
            profile = "pytorch-" + name.replace("_", "-") + ".json"
            config = load(ROOT / "deploy/llama-swap/profiles" / profile)["worker"]
            engine = MagicMock()
            engine.model = "base"
            engine.decode.return_value = ["image"]
            engine.inference_mode.return_value = nullcontext()
            engine.camera_view.return_value = ("pixels", "normal", "test", 512, 512)
            engine.encode_anygles.return_value = ("positive", "control")
            engine.apply_lora.side_effect = lambda filename, strength: setattr(engine, "model", engine.model + "+" + filename)
            engine.enable_anygles.side_effect = lambda *a, **k: setattr(engine, "model", engine.model + "+adapter")
            with patch.object(parent, "Krea2", return_value=engine), \
                 patch.object(parent, "image_tensor", return_value="pixels"), \
                 patch.object(parent, "png_base64", return_value="png"):
                workflow = module.Workflow(config)
                request = module.parse_request({"prompt": "test"}, "test")
                for selected in ("skye", None, None):
                    workflow.generate(replace(request, lora_profile=selected))
                    self.assertTrue(engine.model.endswith("+adapter"))
                    self.assertEqual(engine.model.count("+adapter"), 1)
                self.assertEqual(engine.enable_anygles.call_count, 3)
                self.assertEqual(engine.enable_anygles.call_args.kwargs["strength"], workflow.ADAPTER_STRENGTH)

    def test_same_named_stack_works_for_generation_and_editing(self):
        worker = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2-edit.json")["worker"]
        edit = importlib.import_module("inference_service.workflows.krea2_edit")
        generate = importlib.import_module("inference_service.workflows.kreation")
        for module in (edit, generate):
            engine = MagicMock()
            engine.model = "base"
            engine.decode.return_value = ["image"]
            def apply(filename, strength):
                engine.model += "+" + filename
            engine.apply_lora.side_effect = apply
            config = dict(worker)
            if module is generate:
                config.pop("required_loras")
            with patch.object(module, "Krea2", return_value=engine), patch.object(edit, "MacVAE"), \
                 patch.object(edit, "image_tensor", return_value="pixels"), \
                 patch.object(edit, "grounded_encode", return_value=("positive", "negative")), \
                 patch.object(module, "png_base64", return_value="png"):
                workflow = module.Workflow(config)
                request = module.parse_request({"prompt": "test", "seed": 1}, "test")
                workflow.generate(replace(request, lora_profile="skye"))
                expected = worker["lora_profiles"]["skye"]
                self.assertTrue(engine.model.endswith("+" + "+".join(x["filename"] for x in expected)))
                self.assertEqual("krea2_identity_edit_v1_2.safetensors" in engine.model, module is edit)


class PyTorchServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        config = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        config["worker"]["command"] = [sys.executable, str(ROOT / "tests/inference/fake_torch_worker.py")]
        config["worker"]["stop_timeout"] = 0.5
        config["queue"].update(max_waiting=1, overflow_policy="reject", wait_timeout=0.1, execution_timeout=2)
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

    async def test_multiple_edit_references_reach_worker_in_order(self):
        self.service.workflow = importlib.import_module("inference_service.workflows.qwen_edit")
        references = [b"\x89PNG\r\n\x1a\nfirst", b"\x89PNG\r\n\x1a\nsecond"]
        for key in ("image", "image[]", "images", "images[]"):
            form = FormData()
            form.add_field("prompt", "combine")
            for data in references:
                form.add_field(key, data, filename="ref.png", content_type="image/png")
            response = await self.client.post("/v1/images/edits", data=form)
            self.assertEqual(response.status, 200, await response.text())
            echoed = json.loads(base64.b64decode((await response.json())["data"][0]["b64_json"])[8:])
            self.assertEqual([base64.b64decode(x) for x in echoed["images_b64"]], references)
        urls = ["data:image/png;base64," + base64.b64encode(x).decode() for x in references]
        for key in ("images", "images[]"):
            response = await self.client.post("/v1/images/edits", json={"prompt":"combine",key:[{"image_url":x} for x in urls]})
            self.assertEqual(response.status,200,await response.text())
            echoed=json.loads(base64.b64decode((await response.json())["data"][0]["b64_json"])[8:])
            self.assertEqual([base64.b64decode(x) for x in echoed["images_b64"]],references)
        response=await self.client.post("/v1/images/edits",json={"prompt":"combine","images":urls*9})
        self.assertEqual(response.status,400)
        self.service.workflow=importlib.import_module("inference_service.workflows.krea2_edit")
        response=await self.client.post("/v1/images/edits",json={"prompt":"combine","images":urls})
        self.assertEqual(response.status,400)
        self.assertEqual((await response.json())["error"]["code"],"too_many_images")

    async def test_firered_and_flux_multi_reference_edit_contracts(self):
        refs=["data:image/png;base64,"+base64.b64encode(b"\x89PNG\r\n\x1a\n"+bytes([i])).decode() for i in range(4)]
        for workflow,count in (("firered_edit",3),("flux2_klein",4)):
            self.service.workflow=importlib.import_module("inference_service.workflows."+workflow)
            response=await self.client.post("/v1/images/edits",json={"prompt":"combine","images":refs[:count]})
            self.assertEqual(response.status,200,await response.text())
            echoed=json.loads(base64.b64decode((await response.json())["data"][0]["b64_json"])[8:])
            self.assertEqual(len(echoed["images_b64"]),count)
            if workflow=="firered_edit":
                rejected=await self.client.post("/v1/images/edits",json={"prompt":"combine","images":refs})
                self.assertEqual(rejected.status,400)
            else:
                self.assertEqual((await self.post()).status,200)

    async def test_requests_park_while_an_existing_job_reloads_its_worker(self):
        self.service.config["queue"].update(overflow_policy="wait",wait_timeout=0)
        entered,resume=asyncio.Event(),asyncio.Event()
        execute=self.service.execute
        async def reload_then_execute(options,seed,image):
            if options.prompt=="reload":
                self.service.ready=False; entered.set()
                await resume.wait(); self.service.ready=True
            return await execute(options,seed,image)
        with patch.object(self.service,"execute",reload_then_execute):
            first=asyncio.create_task(self.post("reload")); await entered.wait()
            second=asyncio.create_task(self.post("next"))
            async with asyncio.timeout(2):
                while self.service.pending<2: await asyncio.sleep(.01)
            self.assertFalse(second.done())
            resume.set()
            responses=await asyncio.gather(first,second)
            self.assertEqual([r.status for r in responses],[200,200])

    async def test_persistent_worker_and_request_defaults(self):
        pid = self.service.process.pid
        for _ in range(2):
            response = await self.post(seed=42)
            self.assertEqual(response.status, 200)
            body = await response.json()
            self.assertNotIn('_gpu_peak', body['data'][0])
            health = await (await self.client.get('/health')).json()
            self.assertEqual(health['last_gpu_peak']['allocated_bytes'], 1048576)
            payload = base64.b64decode(body["data"][0]["b64_json"])[8:]
            self.assertEqual(json.loads(payload)["steps"], 8)
            self.assertEqual(self.service.process.pid, pid)

    async def test_dynamic_profile_switch_reaps_old_worker_before_reserving_and_loading(self):
        previous = self.service.process
        self.service.config['dynamic_gpu_policy'] = '/tmp/fake-policy.json'
        self.service.gpu_lease = {'token': 'image', 'peak_mib': 7000}
        def acquire(token, config, profile, pixels):
            self.assertIsNotNone(previous.returncode)
            self.assertGreaterEqual(released.call_count, 2)
            self.assertEqual(profile, 'base')
            self.assertEqual(token, 'image')
            return {'reservation_mib': 6000, 'lora_profile': 'base'}
        with patch('inference_service.gpu_budget.resident_client_memory', side_effect=[1024**2, 0]) as released, \
             patch('inference_service.dynamic_budget.Budget') as budget:
            budget.return_value.switch_image.side_effect = acquire
            response = await self.post(lora_profile='base')
            self.assertEqual(response.status, 200)
        self.assertNotEqual(previous.pid, self.service.process.pid)
        self.assertEqual(self.service.gpu_lease['peak_mib'], 6000)
        self.assertEqual(self.service.lora_profile, 'base')

    async def test_failed_dynamic_switch_does_not_load_unreserved_profile(self):
        previous = self.service.process
        self.service.config['dynamic_gpu_policy'] = '/tmp/fake-policy.json'
        self.service.gpu_lease = {'token': 'image', 'peak_mib': 7000}
        with patch('inference_service.dynamic_budget.Budget') as budget:
            budget.return_value.switch_image.side_effect = RuntimeError('active text prevented shrink')
            response = await self.post(lora_profile='base')
            self.assertEqual(response.status, 503)
        self.assertIsNotNone(previous.returncode)
        self.assertEqual(self.service.process.pid, previous.pid)
        self.assertEqual(self.service.gpu_lease['peak_mib'], 7000)

    async def test_named_stack_reaches_worker_and_bad_names_do_not_kill_it(self):
        pid = self.service.process.pid
        response = await self.post(lora_profile="base")
        self.assertEqual(response.status, 200)
        body = await response.json()
        self.assertEqual(json.loads(base64.b64decode(body["data"][0]["b64_json"])[8:])["lora_profile"], "base")
        for profile in ("../weights", "missing", 42, [], "", False):
            response = await self.post(lora_profile=profile)
            self.assertEqual(response.status, 400)
        self.assertEqual((await self.post()).status, 200)
        self.assertEqual(self.service.process.pid, pid)
        self.service.config["worker"].pop("lora_profiles")
        self.assertEqual((await self.post(lora_profile="base")).status, 400)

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
        self.service.workflow = importlib.import_module("inference_service.workflows.krea2_edit")
        self.assertEqual((await self.post()).status, 400)
        form = FormData()
        form.add_field("model", "kreation")
        form.add_field("prompt", "Change the color")
        form.add_field("lora_profile", "skye")
        image = b"\x89PNG\r\n\x1a\nfixture"
        form.add_field("image", image, filename="fixture.png", content_type="image/png")
        response = await self.client.post("/v1/images/edits", data=form)
        self.assertEqual(response.status, 200)
        result = await response.json()
        echoed = json.loads(base64.b64decode(result["data"][0]["b64_json"])[8:])
        self.assertEqual(base64.b64decode(echoed["image_b64"]), image)
        self.assertEqual(echoed["lora_profile"], "skye")


class PyTorchRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_router_rewrites_alias_for_python_workflow(self):
        def port():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                return sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            profile = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
            profile["worker"]["command"] = [sys.executable, str(ROOT / "tests/inference/fake_torch_worker.py")]
            path = folder / "service.json"
            path.write_text(json.dumps(profile))
            config = {"startPort": port(), "healthCheckTimeout": 10, "models": {"kreation": {
                "cmd": shlex.join([sys.executable, "-m", "inference_service", "--config", str(path)]) + " --port ${PORT}",
                "aliases": ["krea2", "comfy-krea2"], "useModelName": "kreation", "checkEndpoint": "/health", "ttl": 0}}}
            router_config = folder / "router.json"
            router_config.write_text(json.dumps(config))
            public_port = port()
            with (folder / "router.log").open("wb") as log:
                router = await asyncio.create_subprocess_exec(str(ROOT / "build/llama-swap/llama-swap"),
                    "-config", str(router_config), "-listen", f"127.0.0.1:{public_port}",
                    stdout=log, stderr=log, cwd=ROOT)
                try:
                    async with ClientSession() as session:
                        async with asyncio.timeout(5):
                            while True:
                                try:
                                    async with session.get(f"http://127.0.0.1:{public_port}/health") as r:
                                        if r.status == 200:
                                            break
                                except OSError:
                                    pass
                                await asyncio.sleep(0.02)
                        for alias in ("kreation", "krea2", "comfy-krea2"):
                            async with session.post(f"http://127.0.0.1:{public_port}/v1/images/generations",
                                json={"model": alias, "prompt": "cup", "seed": 42}) as r:
                                result = await r.json()
                                self.assertEqual(r.status, 200, result)
                                self.assertEqual(result["model"], "kreation")
                        original_pid = router.pid
                        async with session.post(f"http://127.0.0.1:{public_port}/v1/images/generations",
                            json={"model": "kreation", "prompt": "oom"}) as r:
                            self.assertEqual(r.status, 502)
                        async with session.get(f"http://127.0.0.1:{public_port}/health") as r:
                            self.assertEqual(r.status, 200)
                        self.assertIsNone(router.returncode)
                        self.assertEqual(router.pid, original_pid)
                        async with session.post(f"http://127.0.0.1:{public_port}/api/models/unload/kreation") as r:
                            self.assertEqual(r.status, 200)
                        async with session.post(f"http://127.0.0.1:{public_port}/v1/images/generations",
                            json={"model": "kreation", "prompt": "recovered"}) as r:
                            self.assertEqual(r.status, 200)
                finally:
                    router.terminate()
                    await asyncio.wait_for(router.wait(), 10)


class MemoryAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_refusal_without_starting_worker_and_recovery(self):
        config = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        config["worker"]["minimum_available_ram_gib"] = 16
        config["worker"]["command"] = [sys.executable, str(ROOT / "tests/inference/fake_torch_worker.py")]
        app = create_app(config)
        client = TestClient(TestServer(app))
        try:
            with patch("inference_service.pytorch.available_ram", return_value=8 * 1024 ** 3):
                await client.start_server()
                self.assertIsNone(app[SERVICE].process)
                health = await client.get("/health")
                self.assertEqual(health.status, 200)
                self.assertFalse((await health.json())["ready"])
                response = await client.post("/v1/images/generations", json={"prompt": "cup"})
                self.assertEqual(response.status, 503)
                error = (await response.json())["error"]
                self.assertEqual(error["code"], "insufficient_memory")
                self.assertIn("16 GiB", error["message"])
                self.assertIn("8.00 GiB", error["message"])
                self.assertIsNone(app[SERVICE].process)
            with patch("inference_service.pytorch.available_ram", return_value=16 * 1024 ** 3):
                response = await client.post("/v1/images/generations", json={"prompt": "cup"})
                self.assertEqual(response.status, 200, await response.text())
        finally:
            await client.close()

    def test_killed_worker_message_does_not_claim_confirmed_oom(self):
        message = worker_exit_message("model", -9)
        self.assertIn("SIGKILL", message)
        self.assertIn("may have run out", message)
        self.assertIn("externally", message)
        self.assertIn("exit code 1", worker_exit_message("model", 1))

    def test_cgroup_limit_caps_host_available_memory(self):
        values = {
            "/proc/meminfo": "MemAvailable: 33554432 kB",
            "/proc/self/cgroup": "0::/test",
            "/sys/fs/cgroup/test/memory.max": str(16 * 1024 ** 3),
            "/sys/fs/cgroup/test/memory.current": str(12 * 1024 ** 3),
            "/sys/fs/cgroup/memory.max": "max",
            "/sys/fs/cgroup/memory.current": "0",
        }
        with patch.object(Path, "read_text", lambda path: values[str(path)]), patch.object(Path, "exists", lambda path: str(path) in values):
            self.assertEqual(available_ram(), 4 * 1024 ** 3)

    def test_minimum_ram_profile_validation(self):
        original = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for value in (-1, True, "16", float("nan"), float("inf")):
                with self.subTest(value=value):
                    original["worker"]["minimum_available_ram_gib"] = value
                    path.write_text(json.dumps(original))
                    with self.assertRaisesRegex(ValueError, "minimum_available_ram_gib"):
                        load(path)
            for value in (0, 16, 16.5):
                original["worker"]["minimum_available_ram_gib"] = value
                path.write_text(json.dumps(original))
                self.assertEqual(load(path)["worker"]["minimum_available_ram_gib"], value)


class MacAuxiliaryTests(unittest.TestCase):
    def test_edit_workflow_loads_no_local_encoder_or_vae(self):
        module = importlib.import_module("inference_service.workflows.krea2_edit")
        config = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2-edit.json")["worker"]
        with patch.object(module, "Krea2") as engine, patch.object(module, "MacVAE") as remote:
            module.Workflow(config)
            self.assertIsNone(engine.call_args.kwargs["vae"])
            engine.return_value.load_clip.assert_not_called()
            engine.return_value.load_vae.assert_not_called()
            self.assertIs(engine.return_value.vae, remote.return_value)
            remote.assert_called_once_with(engine.return_value.wire, config["mac_auxiliary"])

    def test_remote_grounding_preserves_template_and_conditioning_extras(self):
        module = importlib.import_module("inference_service.mac_aux")
        wire, edit = MagicMock(), MagicMock()
        edit.Krea2EditGroundedEncode.return_value._template.return_value = "grounded:{}"
        wire.pack_images.return_value = ([None], {"image_0": "pixels"})
        wire.pack.return_value = b"request"
        wire.unpack.return_value = ({"positive": {"tag": "p"}, "negative": {}},
            {"positive.cond": "positive", "positive.mask": "mask", "negative.cond": "negative"})
        with patch.object(module.urllib.request, "urlopen") as http:
            http.return_value.__enter__.return_value.read.return_value = b"response"
            result = module.grounded_encode(wire, edit, "pixels", "blue shirt", "", grounding_px=768,
                encoder_url="http://127.0.0.1:8201/encode")
        metadata = wire.pack.call_args.args[0]
        self.assertEqual(metadata["prompt"], "grounded:blue shirt")
        self.assertEqual(metadata["negative_prompt"], "grounded:")
        self.assertEqual(result, ([["positive", {"tag": "p", "mask": "mask"}]], [["negative", {}]]))
        self.assertEqual(http.call_args.args[0].full_url, "http://127.0.0.1:8201/encode")


class KreaMXFP4Tests(unittest.TestCase):
    def test_private_model_loader_and_mac_vae(self):
        module = importlib.import_module("inference_service.models.krea2")
        wire = object()
        def initialize(engine, worker):
            engine.wire = wire
        with patch.object(module.Diffusion, "__init__", initialize), \
                patch.object(module.Krea2, "extension") as extension, \
                patch.object(module, "MacVAE") as vae, \
                patch.object(module.Krea2, "load_model") as stock, \
                patch.object(module.Krea2, "load_vae") as local_vae:
            extension.return_value.QuarkMXFP4Loader.return_value.load_unet.return_value = ("quantized-model",)
            engine = module.Krea2({"mac_auxiliary": {"remote": True}},
                model="krea2_turbo_quark_mxfp4.safetensors", vae="qwen_image_vae.safetensors")
            self.assertEqual(engine.model, "quantized-model")
            self.assertIs(engine.vae, vae.return_value)
            extension.return_value.QuarkMXFP4Loader.return_value.load_unet.assert_called_once_with(
                "krea2_turbo_quark_mxfp4.safetensors")
            vae.assert_called_once_with(wire, {"remote": True})
            stock.assert_not_called()
            local_vae.assert_not_called()

    def test_spaceship_expansion_does_not_load_local_llm(self):
        module = importlib.import_module("inference_service.workflows.spaceship")
        with patch.object(module, "Krea2") as engine:
            workflow = module.Workflow(load(ROOT / "deploy/llama-swap/profiles/pytorch-spaceship.json")["worker"])
            request = module.parse_request({"prompt": "teapot", "expand_prompt": True}, "spaceship")
            with self.assertRaises(APIError) as error:
                workflow.generate(request)
            self.assertEqual(error.exception.status, 503)
            engine.return_value.load_clip.assert_not_called()
            engine.return_value.sample.assert_not_called()


class MultiReferenceConditioningTests(unittest.TestCase):
    def test_qwen_canvas_and_conditioning_area_follow_requested_size(self):
        module=importlib.import_module("inference_service.workflows.qwen_edit")
        workflow=object.__new__(module.Workflow); workflow.engine=MagicMock()
        workflow.engine.encode.return_value=("positive","negative","latent")
        workflow.engine.decode.return_value=["output"]
        request=replace(module.parse_request({"prompt":"combine","size":"768x512"},"qwen-edit"),images_b64=("first","second"))
        with patch.object(module,"image_tensor",side_effect=["canvas","reference"] ) as tensor,patch.object(module,"fit_reference_tensor",return_value="fitted-reference") as fit,patch.object(module,"png_base64",return_value="png"):
            self.assertEqual(workflow.generate(request),"png")
        self.assertEqual(tensor.call_args_list,[unittest.mock.call("first",canvas_size=(768,512)),unittest.mock.call("second")])
        kwargs=workflow.engine.encode.call_args.kwargs
        self.assertEqual(kwargs['images'],["canvas","fitted-reference"])
        self.assertEqual(kwargs['resolution'],0)
        self.assertAlmostEqual(fit.call_args.args[1]**2,768*512)
        workflow.engine.sample.assert_called_once_with("latent","positive","negative",seed=request.seed,steps=request.steps,
            cfg=1,sampler="euler",scheduler="simple",denoise=1)

    def test_firered_uses_requested_canvas_without_dropping_references(self):
        module=importlib.import_module("inference_service.workflows.firered_edit")
        workflow=object.__new__(module.Workflow); workflow.engine=MagicMock()
        workflow.engine.inference_mode.return_value=nullcontext()
        workflow.engine.scale_reference.side_effect=["scaled-first","scaled-second"]
        workflow.engine.decode.return_value=["output"]
        request=replace(module.parse_request({"prompt":"combine","size":"512x768"},"firered-edit"),images_b64=("first","second"))
        with patch.object(module,"image_tensor",side_effect=["first-pixels","second-pixels","canvas"]) as tensor,patch.object(module,"png_base64",return_value="png"):
            self.assertEqual(workflow.generate(request),"png")
        self.assertEqual(tensor.call_args_list[-1],unittest.mock.call("first",canvas_size=(512,768)))
        workflow.engine.encode_image.assert_called_once_with("canvas")
        self.assertEqual(workflow.engine.encode_edit.call_args_list,[unittest.mock.call("combine",["scaled-first","scaled-second"]),unittest.mock.call("",["scaled-first","scaled-second"])])


    def test_firered_keeps_reloadable_quantized_weights_out_of_inference_tensor_mode(self):
        from inference_service.models.firered import FireRed
        torch=SimpleNamespace(no_grad=MagicMock(return_value="no-grad"))
        with patch.dict(sys.modules,{"torch":torch}):
            self.assertEqual(object.__new__(FireRed).inference_mode(),"no-grad")
        torch.no_grad.assert_called_once_with()

    def test_firered_passes_all_images_to_encoder_in_order(self):
        from inference_service.models import firered as module
        engine=object.__new__(module.FireRed); engine.clip=MagicMock(); engine.vae=MagicMock()
        engine.vae.encode.side_effect=["latent-a","latent-b","latent-c"]
        helper=MagicMock(); helper.conditioning_set_values.return_value="conditioned"
        with patch.object(module,"fit_reference_tensor",side_effect=["vision-a","vision-b","vision-c","vae-a","vae-b","vae-c"]),patch.dict(sys.modules,{"node_helpers":helper}):
            self.assertEqual(engine.encode_edit("combine",["a","b","c"]),"conditioned")
        call=engine.clip.tokenize.call_args
        self.assertEqual(call.kwargs['images'],["vision-a","vision-b","vision-c"])
        self.assertTrue(call.args[0].endswith("Picture 3: <|vision_start|><|image_pad|><|vision_end|>combine"))
        helper.conditioning_set_values.assert_called_once_with(engine.clip.encode_from_tokens_scheduled.return_value,
            {"reference_latents":["latent-a","latent-b","latent-c"]},append=True)

    def test_flux_appends_each_letterboxed_reference_to_conditioning(self):
        from inference_service.models import flux2 as module
        reference=MagicMock(); reference.execute.side_effect=[("with-a",),("with-a-b",)]
        engine=object.__new__(module.Flux2); engine.encode_image=MagicMock(side_effect=["latent-a","latent-b"])
        with patch.object(module,"fit_reference_tensor",side_effect=["a-fitted","b-fitted"]) as fit,patch.dict(sys.modules,{
                "comfy_extras.nodes_edit_model":SimpleNamespace(ReferenceLatent=reference)}):
            self.assertEqual(engine.add_references("text",["a","b"]),"with-a-b")
        self.assertEqual(fit.call_args_list,[unittest.mock.call("a",1024,16,method="lanczos"),unittest.mock.call("b",1024,16,method="lanczos")])
        self.assertEqual(reference.execute.call_args_list,[unittest.mock.call("text","latent-a"),unittest.mock.call("with-a","latent-b")])


class QwenMXFP4Tests(unittest.TestCase):
    def test_multiple_references_reach_both_conditioning_and_latents(self):
        from inference_service.models.qwen_image_2_1 import QwenImage2_1
        engine=object.__new__(QwenImage2_1); engine.vae=object(); engine.remote=MagicMock()
        engine.remote.TextEncodeQwenImage21Remote.execute.return_value=("positive","negative","latent")
        self.assertEqual(engine.encode("combine",images=["first","second"],resolution=512),("positive","negative","latent"))
        engine.remote.TextEncodeQwenImage21Remote.execute.assert_called_once_with("combine","",vae=engine.vae,
            resolution=512,images={"image_1":"first","image_2":"second"})


    def test_model_and_vae_load_without_local_auxiliary_weights(self):
        module = importlib.import_module("inference_service.models.qwen_image_2_1")
        wire = object()
        def initialize(engine, worker):
            engine.wire = wire
        with patch.object(module.Diffusion, "__init__", initialize), \
                patch.object(module.QwenImage2_1, "extension") as extension, \
                patch.object(module, "MacVAE") as vae, \
                patch.object(module.QwenImage2_1, "load_model") as stock, \
                patch.object(module.QwenImage2_1, "load_vae") as local_vae:
            extension.return_value.QuarkMXFP4Loader.return_value.load_unet.return_value = ("mxfp4-model",)
            engine = module.QwenImage2_1({"mac_auxiliary": {"mac": True}},
                model="qwen_image_2_1_quark_mxfp4.safetensors", vae="qwen_image_2.1_vae_bf16.safetensors")
            self.assertEqual(engine.model, "mxfp4-model")
            self.assertIs(engine.vae, vae.return_value)
            vae.assert_called_once_with(wire, {"mac": True})
            stock.assert_not_called()
            local_vae.assert_not_called()


class TorchBudgetTests(unittest.TestCase):
    def test_invalid_torch_budgets_are_rejected_before_worker_start(self):
        original = load(ROOT / "deploy/llama-swap/profiles/pytorch-krea2.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            for value in (0, -1, True, "2.5", float("nan"), float("inf")):
                original["worker"]["max_torch_vram_gib"] = value
                path.write_text(json.dumps(original))
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_torch_vram_gib"):
                    load(path)
            original["worker"]["max_torch_vram_gib"] = 2.5
            path.write_text(json.dumps(original))
            self.assertEqual(load(path)["worker"]["max_torch_vram_gib"], 2.5)
