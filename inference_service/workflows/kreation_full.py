"""Kreation at the original full-resolution defaults, using MXFP4 and Mac auxiliaries."""
from ..image_requests import parse_image_request
from .kreation import Workflow


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=8, max_pixels=1536**2)
