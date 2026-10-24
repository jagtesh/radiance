"""Ticket-authorized binary uploads: file bytes never enter MCP arguments."""

import asyncio
import hashlib
import secrets
import time
from dataclasses import dataclass, field

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .inputs import IMAGE_LIMIT, image_type
from .runner import Runner

TICKET_TTL = 600
TICKET_LIMIT = 128


@dataclass
class Ticket:
    expires_at: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    sha256: str | None = None
    result: dict | None = None


class Uploads:
    def __init__(self, runner: Runner, public_url: str):
        self.runner = runner
        self.public_url = public_url.rstrip("/")
        self.tickets: dict[str, Ticket] = {}
        self.transfer_slots = asyncio.Semaphore(2)

    def create_ticket(self) -> dict:
        now = time.time()
        self.tickets = {
            key: ticket for key, ticket in self.tickets.items() if ticket.expires_at > now
        }
        if len(self.tickets) >= TICKET_LIMIT:
            raise ValueError("Too many upload tickets; reuse an existing ticket or wait for expiry")
        token = secrets.token_hex(32)
        ticket = Ticket(now + TICKET_TTL)
        self.tickets[token] = ticket
        url = f"{self.public_url}/uploads/{token}"
        return {
            "upload_url": url,
            "method": "PUT",
            "expires_at": int(ticket.expires_at),
            "max_bytes": IMAGE_LIMIT,
            "accepted_types": ["image/png", "image/jpeg", "image/webp"],
            "instructions": "Use your shell/file-transfer tool to PUT the ORIGINAL local image "
            "directly to upload_url. Do not read or base64-encode the image in model context. "
            "The HTTP response contains a small JSON object; pass its image filename to "
            "edit_image or generate_video. No MCP Authorization header is needed for this "
            "ticket URL. It expires in 10 minutes; retries must send the same file.",
            "command_template": "curl --fail-with-body --silent --show-error --upload-file "
            f"'/absolute/path/to/original-image.png' '{url}'",
        }

    @staticmethod
    def error(message: str, status: int) -> JSONResponse:
        return JSONResponse(
            {"error": message}, status_code=status, headers={"Cache-Control": "no-store"}
        )

    async def receive(self, request: Request) -> JSONResponse:
        ticket = self.tickets.get(request.path_params["token"])
        if ticket is None:
            return self.error("Unknown upload ticket; call upload_image() for a new URL", 404)
        if ticket.expires_at <= time.time():
            return self.error("Upload ticket expired; call upload_image() for a new URL", 410)
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                length = int(content_length)
            except ValueError:
                return self.error("Invalid Content-Length", 400)
            if length < 0:
                return self.error("Invalid Content-Length", 400)
            if length > IMAGE_LIMIT:
                return self.error("Image exceeds 32 MiB", 413)
        # Serialize concurrent retries and bound memory to one body per ticket.
        async with self.transfer_slots, ticket.lock:
            if ticket.expires_at <= time.time():
                return self.error("Upload ticket expired; call upload_image() for a new URL", 410)
            data = bytearray()
            async for chunk in request.stream():
                if len(data) + len(chunk) > IMAGE_LIMIT:
                    return self.error("Image exceeds 32 MiB", 413)
                data.extend(chunk)
            if ticket.expires_at <= time.time():
                return self.error("Upload ticket expired; call upload_image() for a new URL", 410)
            try:
                mime, _ = image_type(data)
            except ValueError as exc:
                return self.error(str(exc), 400)
            digest = hashlib.sha256(data).hexdigest()
            if ticket.result is not None:
                if digest != ticket.sha256:
                    return self.error(
                        "Ticket already used for a different image; request a new URL", 409
                    )
                return JSONResponse(ticket.result, headers={"Cache-Control": "no-store"})
            try:
                name = await self.runner.upload_bytes(bytes(data))
            except (httpx.HTTPError, OSError, ValueError):
                return self.error("Image upload failed; retry the same file using this URL", 502)
            ticket.sha256 = digest
            ticket.result = {"image": name, "sha256": digest, "bytes": len(data), "mime_type": mime}
            return JSONResponse(ticket.result, headers={"Cache-Control": "no-store"})

    def routes(self) -> list[Route]:
        return [Route("/uploads/{token}", self.receive, methods=["PUT"])]
