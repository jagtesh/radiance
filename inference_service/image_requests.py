"""Small shared image request contract. Workflow defaults live in Python callers."""
from dataclasses import dataclass
import secrets

from .common import APIError


IMAGE_LIMIT = 32 * 1024 * 1024


def image_type(data):
    if not 0 < len(data) <= IMAGE_LIMIT:
        raise APIError(400, "invalid_image", "Image must contain 1–32 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    raise APIError(400, "invalid_image", "Expected PNG, JPEG or WebP")


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    seed: int
    width: int
    height: int
    steps: int
    image_b64: str | None = None
    lora_profile: str | None = None
    images_b64: tuple[str, ...] = ()
    size_explicit: bool = False


def parse_image_request(args, service_id, *, width, height, steps, max_pixels, max_dimension=1536, dimension_multiple=16, prompt_required=True):
    if not isinstance(args, dict):
        raise APIError(400, "invalid_request", "Expected a JSON object")
    allowed = {"model", "prompt", "size", "seed", "steps", "n", "response_format", "quality", "user"}
    unknown = args.keys() - allowed
    if unknown:
        raise APIError(400, "unsupported_parameter", "Unsupported fields: " + ", ".join(sorted(unknown)))
    if args.get("model", service_id) != service_id:
        raise APIError(404, "model_not_found", "This service serves one configured workflow")
    if type(args.get("n", 1)) is not int or args.get("n", 1) != 1:
        raise APIError(400, "unsupported_parameter", "n must be 1")
    if args.get("response_format", "b64_json") != "b64_json":
        raise APIError(400, "unsupported_parameter", "response_format must be b64_json")
    if args.get("quality", "auto") not in ("auto", "standard"):
        raise APIError(400, "unsupported_parameter", "quality must be auto or standard")
    prompt = args.get("prompt", "" if not prompt_required else None)
    if not isinstance(prompt, str) or (prompt_required and not prompt.strip()) or len(prompt) > 20000:
        raise APIError(400, "invalid_prompt", "prompt must contain 1–20000 characters")
    seed = args.get("seed", secrets.randbelow(2**53))
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise APIError(400, "invalid_seed", "seed must be an integer in 0..2^53-1")
    size = args.get("size")
    if size not in (None, "auto"):
        if not isinstance(size, str) or size.count("x") != 1:
            raise APIError(400, "invalid_size", "size must be WIDTHxHEIGHT")
        try:
            width, height = map(int, size.split("x"))
        except ValueError:
            raise APIError(400, "invalid_size", "size must be WIDTHxHEIGHT") from None
    if any(n < 64 or n > max_dimension or n % dimension_multiple for n in (width, height)) or width * height > max_pixels:
        raise APIError(400, "invalid_size", f"size sides must be 64..{max_dimension} in multiples of {dimension_multiple}, at most {max_pixels} pixels")
    steps = args.get("steps", steps)
    if type(steps) is not int or not 1 <= steps <= 100:
        raise APIError(400, "invalid_steps", "steps must be an integer in 1..100")
    return ImageRequest(prompt, seed, width, height, steps, size_explicit=size not in (None, "auto"))


IMAGE_FIELDS = frozenset({'image', 'image[]', 'images', 'images[]'})


def decode_reference(value):
    import base64
    import binascii
    if isinstance(value, dict):
        value = value.get('image_url')
        if isinstance(value, dict):
            value = value.get('url')
    if not isinstance(value, str) or not value.startswith('data:') or ';base64,' not in value:
        raise APIError(400, 'invalid_image', 'JSON images require base64 data URLs; remote URLs are not fetched')
    try:
        data = base64.b64decode(value.split(';base64,', 1)[1], validate=True)
    except (ValueError, binascii.Error):
        raise APIError(400, 'invalid_image', 'Invalid base64 image') from None
    image_type(data)
    return data


async def read_edit_request(request, *, max_images=1):
    """Read references in request order; repeated image fields are not scalar duplicates."""
    import json
    images = []
    total = 0
    fields = {}
    if request.content_type.startswith('multipart/'):
        async for field in await request.multipart():
            data = bytearray()
            while chunk := await field.read_chunk():
                data.extend(chunk)
                total += len(chunk)
                if total > IMAGE_LIMIT + 128 * 1024:
                    raise APIError(413, 'request_too_large', 'Edit upload exceeds the configured body budget')
            if field.name in IMAGE_FIELDS:
                image_type(data)
                images.append(bytes(data))
                if max_images is not None and len(images) > max_images:
                    raise APIError(400, 'too_many_images', f'This workflow supports at most {max_images} reference images')
            else:
                if field.name in fields:
                    raise APIError(400, 'invalid_request', 'Duplicate form field: ' + str(field.name))
                fields[field.name] = bytes(data)
        if sum(map(len, fields.values())) > 128 * 1024:
            raise APIError(413, 'request_too_large', 'Request fields exceed 128 KiB')
        body = {key: value.decode('utf-8') for key, value in fields.items()}
        for key in ('seed', 'steps', 'n', 'seconds', 'fps'):
            if key in body:
                body[key] = int(body[key])
        for key in ('yaw', 'elevation', 'distance'):
            if key in body:
                body[key] = float(body[key])
        for key in ('darkbrush', 'expand_prompt'):
            if key in body:
                if body[key] not in ('true', 'false'):
                    raise APIError(400, 'invalid_request', f'{key} must be true or false')
                body[key] = body[key] == 'true'
    elif request.content_type == 'application/json':
        raw = await request.read()
        if len(raw) > IMAGE_LIMIT + 128 * 1024:
            raise APIError(413, 'request_too_large', 'Edit request exceeds the configured body budget')
        body = json.loads(raw)
        if not isinstance(body, dict):
            raise APIError(400, 'invalid_request', 'Expected a JSON object')
        for key in list(body):
            if key not in IMAGE_FIELDS:
                continue
            values = body.pop(key)
            values = values if isinstance(values, list) else [values]
            for value in values:
                images.append(decode_reference(value))
                if max_images is not None and len(images) > max_images:
                    raise APIError(400, 'too_many_images', f'This workflow supports at most {max_images} reference images')
    else:
        raise APIError(415, 'unsupported_media_type', 'Edits require multipart/form-data or application/json')
    if not images:
        raise APIError(400, 'invalid_image', 'At least one reference image is required')
    return body, images
