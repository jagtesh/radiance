"""Shared bounded admission and OpenAI-style errors; independent of inference engines."""
import asyncio
from aiohttp import ClientError, web


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message



class QueuedService:
    async def generate(self, request):
        if self.closing or not self.ready or self.process.returncode is not None:
            raise APIError(503, "not_ready", "Model engine is not ready")
        if self.pending >= 1 + self.config["queue"]["max_waiting"]:
            raise APIError(429, "queue_full", "Model queue is full")
        self.pending += 1
        acquired = False
        try:
            async with asyncio.timeout(self.config["queue"]["body_timeout"]):
                payload, seed, image = await self.parse(request)
            try:
                await asyncio.wait_for(self.lock.acquire(), self.config["queue"]["wait_timeout"])
                acquired = True
            except TimeoutError:
                raise APIError(429, "queue_timeout", "Model queue wait expired") from None
            if self.closing or not self.ready:
                raise APIError(503, "not_ready", "Model engine stopped while queued")
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError()
            self.active = True
            try:
                async with asyncio.timeout(self.config["queue"]["execution_timeout"]):
                    result = await self.execute(payload, seed, image)
                return web.json_response(result)
            except BaseException:
                # Hold the queue slot until cancellation settles or the engine exits.
                cleanup = asyncio.create_task(self.abort_job())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
                raise
        finally:
            if acquired:
                self.active = False
                self.lock.release()
            self.pending -= 1


@web.middleware
async def errors(request, handler):
    try:
        return await handler(request)
    except APIError as exc:
        return web.json_response({"error": {"code": exc.code, "message": exc.message}}, status=exc.status,
                                 headers={"Retry-After": "5"} if exc.status == 429 else {})
    except (ValueError, KeyError, TypeError, UnicodeError):
        return web.json_response({"error": {"code": "invalid_request", "message": "Invalid request fields"}}, status=400)
    except TimeoutError:
        return web.json_response({"error": {"code": "request_timeout", "message": "Model request timed out"}}, status=504)
    except ClientError:
        return web.json_response({"error": {"code": "engine_error", "message": "Private engine connection failed; request was not retried"}}, status=502)

