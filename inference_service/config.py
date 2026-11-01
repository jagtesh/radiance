"""Resolve file-based profiles without launching engines."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    config["config_path"] = str(path)
    if type(config.get("enabled", True)) is not bool:
        raise ValueError("enabled must be a boolean")
    if not isinstance(config.get("id"), str) or not config["id"]:
        raise ValueError("profile requires an id")
    if config.get("kind") not in ("radiance", "comfyui", "pytorch"):
        raise ValueError("profile kind must be radiance, comfyui or pytorch")
    engine_key = "worker" if config["kind"] == "pytorch" else "engine"
    command = config.get("command") if config["kind"] == "radiance" else config.get(engine_key, {}).get("command")
    if not isinstance(command, list) or not command or any(not isinstance(x, str) for x in command):
        raise ValueError("command must be a nonempty argument array")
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
        for key in ("wait_timeout", "execution_timeout", "cancel_timeout", "body_timeout"):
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
        loras = engine.get("loras", [])
        if not isinstance(loras, list):
            raise ValueError("worker loras must be an ordered array")
        for lora in loras:
            if not isinstance(lora, dict) or set(lora) != {"filename", "strength"}:
                raise ValueError("each worker LoRA requires filename and strength")
            filename, strength = lora["filename"], lora["strength"]
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError("worker LoRA filename must be nonempty")
            if type(strength) not in (int, float) or not math.isfinite(strength):
                raise ValueError("worker LoRA strength must be a finite number")
        score = engine.get("oom_score_adj", 500)
        if type(score) is not int or not 0 <= score <= 1000:
            raise ValueError("worker oom_score_adj must be an integer in 0..1000")
        if not config.get("workflow", "").startswith("inference_service.workflows."):
            raise ValueError("workflow must be a Python module in inference_service.workflows")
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
