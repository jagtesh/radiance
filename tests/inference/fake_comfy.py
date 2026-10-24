"""Private ComfyUI stand-in for lifecycle tests; never imports GPU code."""
import argparse
import asyncio
import os
import uuid

from aiohttp import web

PNG = b"\x89PNG\r\n\x1a\nmock-image"


def create_app():
    state = {"submissions": 0, "interrupts": 0, "jobs": {}, "hold": False}

    async def stats(request):
        return web.json_response({"pid": os.getpid(), "parent_pid": os.getppid(),
                                  **{k: v for k, v in state.items() if k != "jobs"}})

    async def prompt(request):
        body = await request.json()
        state["submissions"] += 1
        text = body["prompt"]["1"]["inputs"]["text"]
        if text == "reject":
            return web.json_response({"error": "bad workflow"}, status=400)
        job = str(uuid.uuid4())
        state["jobs"][job] = text
        if text == "ambiguous":
            request.transport.abort()
            return web.Response()
        return web.json_response({"prompt_id": job})

    async def history(request):
        job = request.match_info["job"]
        text = state["jobs"].get(job)
        if text is None or text in ("hold", "ambiguous", "uninterruptible") and not state["hold"]:
            return web.json_response({})
        state["jobs"].pop(job, None)
        return web.json_response({job: {"status": {"completed": True}, "outputs": {
            "3": {"images": [{"filename": "test.png", "type": "output", "subfolder": ""}]}}}})

    async def interrupt(request):
        if "uninterruptible" in state["jobs"].values():
            return web.json_response({"error": "stuck"}, status=500)
        state["interrupts"] += 1
        state["jobs"].clear()
        return web.json_response({})

    async def queue(request):
        if request.method == "POST":
            return web.json_response({})
        return web.json_response({"queue_running": list(state["jobs"]), "queue_pending": []})

    async def release(request):
        state["hold"] = True
        return web.json_response({})

    async def upload(request):
        reader = await request.multipart()
        name = ""
        async for field in reader:
            if field.name == "image":
                name = field.filename
            await field.read()
        return web.json_response({"name": name, "type": "input", "subfolder": ""})

    async def view(request):
        return web.Response(body=PNG, content_type="image/png")

    app = web.Application()
    app.router.add_get("/system_stats", stats)
    app.router.add_post("/prompt", prompt)
    app.router.add_get("/history/{job}", history)
    app.router.add_post("/interrupt", interrupt)
    app.router.add_route("*", "/queue", queue)
    app.router.add_post("/release", release)
    app.router.add_post("/upload/image", upload)
    app.router.add_get("/view", view)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    web.run_app(create_app(), host="127.0.0.1", port=args.port, access_log=None)
