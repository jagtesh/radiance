"""Shared bounded admission and OpenAI-style errors; independent of inference engines."""
import asyncio
from aiohttp import ClientError, web


class APIError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message



class QueuedService:
    async def generate(self, request):
        queue = self.config["queue"]
        if not hasattr(self, "_admission_slots"):
            self._admission_slots = asyncio.Semaphore(1 + queue["max_waiting"])
            self.parked = 0
        if self.closing:
            raise APIError(503, "not_ready", "Model service is shutting down")
        reject = queue.get("overflow_policy", "wait") == "reject"
        if reject and self.pending >= 1 + queue["max_waiting"]:
            raise APIError(429, "queue_full", "Model queue is full")
        self.parked += 1
        try:
            # Park before reading/decoding the body; never grow the parsed job queue.
            await self._admission_slots.acquire()
        finally:
            self.parked -= 1
        self.pending += 1
        acquired = False
        try:
            async with asyncio.timeout(queue["body_timeout"]):
                payload, seed, image = await self.parse(request)
            try:
                timeout = queue.get("wait_timeout", 0)
                await asyncio.wait_for(self.lock.acquire(), timeout if timeout > 0 else None)
                acquired = True
            except TimeoutError:
                raise APIError(429, "queue_timeout", "Model queue wait expired") from None
            # A running job may have unloaded/reloaded its worker for another profile.
            # Observe readiness only after that job has released the execution lock.
            if self.closing or not self.ready or self.process is None or self.process.returncode is not None:
                raise APIError(503, "not_ready", "Model engine is not ready")
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError()
            self.active = True
            try:
                async with asyncio.timeout(queue["execution_timeout"]):
                    result = await self.execute(payload, seed, image)
                return web.json_response(result)
            except BaseException:
                # Keep the execution slot until cancellation settles; never replay work
                # whose execution may already have started.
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
            self._admission_slots.release()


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

