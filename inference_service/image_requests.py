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
        raise APIError(400, "invalid_size", "size exceeds this workflow's limits")
    steps = args.get("steps", steps)
    if type(steps) is not int or not 1 <= steps <= 100:
        raise APIError(400, "invalid_steps", "steps must be an integer in 1..100")
    return ImageRequest(prompt, seed, width, height, steps)
