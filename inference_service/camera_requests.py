"""Typed camera controls shared by Krea Anygles workflows."""
from dataclasses import dataclass, asdict
import math

from .common import APIError
from .image_requests import ImageRequest, parse_image_request


@dataclass(frozen=True)
class CameraRequest(ImageRequest):
    yaw: float = 10
    elevation: float = -30
    distance: float = 0.9


def parse_camera_request(body, service_id, *, yaw, elevation):
    if not isinstance(body, dict):
        raise APIError(400, "invalid_request", "Expected an object")
    body = dict(body)
    controls = {"yaw": body.pop("yaw", yaw), "elevation": body.pop("elevation", elevation),
                "distance": body.pop("distance", 0.9)}
    for name, (low, high) in {"yaw": (-180, 180), "elevation": (-90, 90), "distance": (0.1, 3)}.items():
        value = controls[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise APIError(400, "invalid_camera", f"{name} must be in {low}..{high}")
    if body.get("size", "auto") != "auto":
        raise APIError(400, "unsupported_parameter", "Camera workflow derives size from the source canvas")
    options = parse_image_request(body, service_id, width=1024, height=1024, steps=8,
                                  max_pixels=1536**2, prompt_required=False)
    return CameraRequest(**asdict(options), **controls)
