"""Bounded image transfer without arbitrary filesystem access or URL fetching."""

import base64
import binascii
import hashlib
import re
from pathlib import PurePosixPath

IMAGE_LIMIT = 32 * 1024 * 1024
ARTIFACT = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/image-[0-9]{3,}\.(png|jpg|webp)"
)


def image_type(data: bytes) -> tuple[str, str]:
    if not data or len(data) > IMAGE_LIMIT:
        raise ValueError("Image must contain 1–32 MiB of data")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise ValueError("Only PNG, JPEG and WebP image data is supported")


def decode_image(encoded: str) -> bytes:
    if not isinstance(encoded, str) or len(encoded) > 4 * ((IMAGE_LIMIT + 2) // 3):
        raise ValueError("Image base64 exceeds 32 MiB decoded")
    if encoded.lstrip().startswith(("$(", "`")):
        raise ValueError(
            "MCP arguments are literal JSON: shell commands such as $(cat ...) are not expanded. "
            "Call upload_image() without arguments to get a direct file-upload URL and use "
            "curl --upload-file with the original image. If the image already exists in ComfyUI, "
            "pass its filename directly "
            "to edit_image or generate_video instead."
        )
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError(
            "image_base64 must be raw, valid base64 without a data URL prefix"
        ) from None
    image_type(data)
    return data


def upload_name(data: bytes) -> str:
    _, extension = image_type(data)
    return f"simplegen-{hashlib.sha256(data).hexdigest()}{extension}"


def comfy_reference(value: str) -> dict:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError("image must be a ComfyUI filename or a returned artifact reference")
    kind = "input"
    for suffix, candidate in ((" [output]", "output"), (" [input]", "input"), (" [temp]", "temp")):
        if value.endswith(suffix):
            value, kind = value[: -len(suffix)], candidate
            break
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or ".." in path.parts
        or ":" in value
        or "\\" in value
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError(
            "image must be a relative ComfyUI filename; paths and URLs are not accepted"
        )
    return {
        "filename": path.name,
        "subfolder": str(path.parent) if str(path.parent) != "." else "",
        "type": kind,
    }
