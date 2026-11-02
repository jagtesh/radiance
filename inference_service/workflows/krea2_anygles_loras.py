"""Anygles camera workflow with its distinct default stack and control strength."""
from ..camera_requests import CameraRequest as Request, parse_camera_request
from .krea2_anygles import Workflow as CameraWorkflow

INPUT_KIND = "image"


def parse_request(body, service_id):
    return parse_camera_request(body, service_id, yaw=-30, elevation=10)


class Workflow(CameraWorkflow):
    ADAPTER_STRENGTH = 0.5
