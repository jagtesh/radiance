"""Shared video request shape; fixed two-stage sampling remains in workflows."""
from dataclasses import dataclass, asdict

from .common import APIError
from .image_requests import ImageRequest, parse_image_request


@dataclass(frozen=True)
class VideoRequest(ImageRequest):
    seconds: int = 3
    fps: int = 24
    expand_prompt: bool = False


def parse_video_request(body, service_id, *, width, height, seconds):
    if not isinstance(body, dict):
        raise APIError(400, "invalid_request", "Expected an object")
    body = dict(body)
    duration = body.pop("seconds", seconds)
    fps = body.pop("fps", 24)
    expand = body.pop("expand_prompt", False)
    if type(expand) is not bool:
        raise APIError(400, "invalid_request", "expand_prompt must be a boolean")
    if type(duration) is not int or not 1 <= duration <= 10:
        raise APIError(400, "invalid_duration", "seconds must be an integer in 1..10")
    if type(fps) is not int or fps != 24:
        raise APIError(400, "unsupported_parameter", "This workflow uses 24 fps")
    if "steps" in body:
        raise APIError(400, "unsupported_parameter", "This workflow uses fixed two-stage sigma schedules")
    options = parse_image_request(body, service_id, width=width, height=height, steps=8,
        max_pixels=1280 * 768, max_dimension=1280, dimension_multiple=64)
    return VideoRequest(**asdict(options), seconds=duration, fps=fps, expand_prompt=expand)
