"""Resolve file-based profiles without launching engines."""
import json
import math
from pathlib import Path

from .lora_profiles import load_profiles, resolve_profile, validate_stack

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    config["config_path"] = str(path)
    if type(config.get("enabled", True)) is not bool:
        raise ValueError("enabled must be a boolean")
    if not isinstance(config.get("id"), str) or not config["id"]:
        raise ValueError("profile requires an id")
    if config.get("kind") not in ("radiance", "radiance-image", "comfyui", "pytorch"):
        raise ValueError("profile kind must be radiance, radiance-image, comfyui or pytorch")
    engine_key = "worker" if config["kind"] == "pytorch" else "engine"
    command = config.get("command") if config["kind"] in ("radiance", "radiance-image") else config.get(engine_key, {}).get("command")
    if not isinstance(command, list) or not command or any(not isinstance(x, str) for x in command) or not command[0]:
        raise ValueError("command must be a nonempty argument array")
    if config["kind"] == "radiance-image":
        peak = config.get("peak_vram_mib")
        if type(peak) is not int or peak <= 0:
            raise ValueError("native image peak_vram_mib must be a positive integer")
        environment = config.get("environment", {})
        if not isinstance(environment, dict) or any(not isinstance(k, str) or not k or '=' in k or '\0' in k or not isinstance(v, str) or '\0' in v for k, v in environment.items()):
            raise ValueError("native image environment must map valid names to string values")
        # Resolve placeholders while checking; a malformed launch must fail before
        # admission changes the shared text cache.
        resolve(command, port=5800, config_path=str(path))
        for value in environment.values():
            value.format(root=str(ROOT))
    dynamic = config.get("dynamic_gpu_policy")
    image_first = config.get("image_first_virtual_kv", False)
    if type(image_first) is not bool:
        raise ValueError("image_first_virtual_kv must be a boolean")
    if image_first and (config["kind"] != "radiance" or dynamic is None):
        raise ValueError("image_first_virtual_kv requires a Radiance profile with dynamic_gpu_policy")
    if dynamic is not None:
        if not isinstance(dynamic, str) or not Path(dynamic).is_absolute():
            raise ValueError("dynamic_gpu_policy must be an absolute policy path")
        policy = json.loads(Path(dynamic).read_text())
        if config["kind"] not in ("radiance", "radiance-image") and config["id"] not in policy.get('image_workflows', policy.get('image_peak_mib', {})):
            raise ValueError("image model has no explicit peak VRAM reservation")
        for key in ("safety_mib", "minimum_kv_mib", "admission_timeout_seconds"):
            if type(policy[key]) is not int or policy[key] <= 0:
                raise ValueError(f"dynamic GPU {key} must be positive")
        if config["kind"] == "radiance-image" and peak <= policy["safety_mib"]:
            raise ValueError("native image peak must exceed the safety margin")
        if config["kind"] == "pytorch" and 'image_workflows' not in policy:
            cap = config["worker"].get("max_torch_vram_gib")
            if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0 or cap * 1024 + 512 > policy["image_peak_mib"][config["id"]]:
                raise ValueError("worker allocator cap exceeds its dynamic GPU envelope; regenerate the mode")
        for value in policy.get("image_peak_mib", {}).values():
            if type(value) is not int or value <= policy["safety_mib"]:
                raise ValueError("image peak must exceed the safety margin")
    shared = config.get("shared_gpu_memory")
    if shared is not None:
        if config["kind"] != "radiance" or not isinstance(shared, dict):
            raise ValueError("shared_gpu_memory requires a Radiance profile")
        if not isinstance(shared.get("device"), str) or not Path(shared["device"]).is_absolute():
            raise ValueError("shared_gpu_memory device must be an absolute sysfs path")
        minimum = shared.get("minimum_headroom_mib")
        if type(minimum) is not int or minimum <= 0:
            raise ValueError("shared_gpu_memory minimum_headroom_mib must be positive")
        if "--gpu-headroom-mib" not in command or "--tp" not in command or command[command.index("--tp") + 1] != "1":
            raise ValueError("shared_gpu_memory requires single-GPU headroom configuration")
        if minimum > int(command[command.index("--gpu-headroom-mib") + 1]):
            raise ValueError("shared GPU minimum exceeds its reservation")
    if config["kind"] == "radiance" and "--max-queued-requests" in command:
        def argument(name, default):
            return int(command[command.index(name) + 1]) if name in command else default
        choices = argument("--max-n", max(8, argument("--max-num-seqs", 1)))
        if choices > argument("--max-queued-requests", 8):
            raise ValueError("Radiance max-n must not exceed max-queued-requests")
    if config["kind"] in ("comfyui", "pytorch"):
        queue = config["queue"]
        if type(queue["max_waiting"]) is not int or queue["max_waiting"] < 0:
            raise ValueError("max_waiting must be a nonnegative integer")
        if queue.get("overflow_policy", "wait") not in ("wait", "reject"):
            raise ValueError("queue overflow_policy must be wait or reject")
        if type(queue.get("wait_timeout", 0)) not in (int, float) or not math.isfinite(queue.get("wait_timeout", 0)) or queue.get("wait_timeout", 0) < 0:
            raise ValueError("wait_timeout must be nonnegative (0 waits until cancellation)")
        for key in ("execution_timeout", "cancel_timeout", "body_timeout"):
            if type(queue[key]) not in (int, float) or queue[key] <= 0:
                raise ValueError(f"{key} must be positive")
        engine = config[engine_key]
        for key in ("startup_timeout", "stop_timeout"):
            if type(engine[key]) not in (int, float) or engine[key] <= 0:
                raise ValueError(f"{key} must be positive")
    if config["kind"] == "pytorch":
        if type(engine.get("comfy_memory_management", False)) is not bool:
            raise ValueError("worker comfy_memory_management must be a boolean")
        minimum = engine.get("minimum_available_ram_gib", 0)
        if type(minimum) not in (int, float) or not math.isfinite(minimum) or minimum < 0:
            raise ValueError("worker minimum_available_ram_gib must be a finite nonnegative number")
        maximum = engine.get("max_torch_vram_gib")
        if maximum is not None and (type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum <= 0):
            raise ValueError("worker max_torch_vram_gib must be a finite positive number")
        if "lora_profiles_file" in engine:
            engine["lora_profiles_file"] = str((path.parent / engine["lora_profiles_file"]).resolve())
            engine["lora_profiles"] = load_profiles(engine["lora_profiles_file"])
            resolve_profile(engine["lora_profiles"], engine.get("default_lora_profile"))
            validate_stack(engine.get("required_loras", []))
        score = engine.get("oom_score_adj", 500)
        if type(score) is not int or not 0 <= score <= 1000:
            raise ValueError("worker oom_score_adj must be an integer in 0..1000")
        if not config.get("workflow", "").startswith("inference_service.workflows."):
            raise ValueError("workflow must be a Python module in inference_service.workflows")
        if dynamic and 'image_workflows' in policy:
            from .image_budget import reservation
            details = reservation(policy, config)
            if details['reservation_mib'] <= policy['safety_mib']:
                raise ValueError('image reservation must exceed safety margin')
    if config["kind"] == "comfyui":
        if type(engine["port"]) is not int or not 1024 <= engine["port"] <= 65535:
            raise ValueError("private engine port must be between 1024 and 65535")
        registry = json.loads((path.parent / config["registry"]).read_text())
        spec = registry["blueprints"][config["blueprint"]]
        graph_path = (path.parent / config["registry"]).parent / spec["workflow"]
        graph = json.loads(graph_path.read_text())
        for target in (*spec["prompt_targets"], *spec["seed_targets"], *spec.get("image_targets", [])):
            graph[target["node"]]["inputs"][target["input"]]
        for output in spec["outputs"]:
            if output not in graph:
                raise ValueError(f"missing output node {output}")
        config["workflow_spec"], config["workflow_graph"] = spec, graph
    return config


def resolve(command, *, port, engine_port=None, config_path=None):
    values = {"root": str(ROOT), "port": str(port)}
    if engine_port is not None:
        values["engine_port"] = str(engine_port)
    if config_path is not None:
        values["config_path"] = str(config_path)
    return [part.format_map(values) for part in command]
