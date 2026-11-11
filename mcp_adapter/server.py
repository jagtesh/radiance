"""Generation, editing, upscaling and video through registered workflows."""

import base64
import json
import re
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from .config import Registry
from .runner import MAX_SEED
from .runner import Runner
from .uploads import Uploads


def resolution_size(resolution):
    if resolution in (None, "auto"):
        return None
    match = re.fullmatch(r"([0-9]+)x([0-9]+)", resolution)
    if match is None:
        raise ValueError("resolution must be WIDTHxHEIGHT, for example 1024x1024")
    return tuple(map(int, match.groups()))


def create_server(
    registry: Registry,
    runner: Runner,
    public_url: str,
    wait_seconds: float = 180,
    uploads: Uploads | None = None,
):
    uploads = uploads or Uploads(runner, public_url)

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            await runner.close()

    names = ", ".join(f"{b.name}: {b.description}" for b in registry.blueprints.values())
    server = MCPServer(
        "comfyui-simplegen",
        version="1.1.1",
        lifespan=lifespan,
        instructions=(
            "Use generate_image(prompt, model) for Krea 2, Qwen Image 2.1 or Kroma 0.3. "
            "Use edit_image(prompt, image, model) for Qwen Image 2.1 or Krea 2 identity edits. "
            "Use generate_video(prompt, image?) for LTX-2.5 R9700 Stable; omitting image "
            "selects text-to-video, supplying image selects image-to-video. "
            "Call upload_image() with NO arguments for an upload URL, then use curl --upload-file "
            "with the original local image path. Only the filename response enters context. "
            "Never read or base64-encode image bytes into model context. Reuse image artifacts directly. "
            f"generate_image remains the text-to-image shortcut. Default: {registry.default_blueprint}. "
            f"Available workflows: {names}. Use run_workflow for any listed workflow. "
            "Legacy model names remain accepted; tools call llama-swap APIs. "
            "Omit seed for a random seed; always report returned seeds and blueprint. "
            "For Krea generation and editing, lora_profile selects a reusable named stack; "
            "omit it for the workflow default. list_capabilities lists stack names. "
            "Do not supply steps or resolution unless the user requests explicit values. "
            "When omitted, each model keeps its saved workflow settings. "
            "Images are returned inline and as permanent, unauthenticated LAN image URLs. "
            "Include the supplied display_markdown in your final conversational reply so the user "
            "can see the image outside the tool log. Do not return only a completion message. "
            "Recipe and metadata links still require the MCP Authorization header. "
            "Only if a call returns pending, use get_generation with its generation_id. "
            "For network retries reuse the same request_id; do not submit another generation."
        ),
    )

    def render(state: dict) -> CallToolResult:
        result = {
            k: v for k, v in state.items() if k not in ("identity", "output_nodes", "updated_at")
        }
        if result["status"] in ("created", "submitting", "queued", "running"):
            result["status"] = "pending"
        result["recipe_url"] = f"{public_url}/artifacts/{state['recipe']}"
        result["metadata_url"] = f"{public_url}/artifacts/{state['generation_id']}/result.json"
        result["artifacts"] = [
            {
                **a,
                "url": f"{public_url}/{'media' if a['mime_type'].startswith('video/') else 'images'}/{a['path']}",
            }
            for a in state["artifacts"]
        ]
        if result["status"] == "pending":
            result["next_action"] = "Call get_generation with generation_id; do not resubmit."
        if state["status"] == "completed":
            result["display_markdown"] = "\n\n".join(
                (
                    f"[View or download video {i}]({artifact['url']})"
                    if artifact["mime_type"].startswith("video/")
                    else f"![Generated image {i}]({artifact['url']})\n\n"
                    f"[View or download image {i}]({artifact['url']})"
                )
                for i, artifact in enumerate(result["artifacts"], 1)
            )
            result["image_link_access"] = (
                "Image links require no authentication and do not expire. "
                "They work while the file is retained and the server is reachable on the LAN."
            )
        content = [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
        if state["status"] == "completed":
            content.append(
                TextContent(
                    type="text",
                    text="Generation completed successfully. Include the following Markdown "
                    "in your final reply (not just the tool log):\n\n" + result["display_markdown"],
                )
            )
        # Keep the response bounded; all originals remain downloadable.
        inline_budget = 16 * 1024 * 1024
        if state["status"] == "completed":
            for artifact in state["artifacts"]:
                if (
                    not artifact["mime_type"].startswith("image/")
                    or artifact["bytes"] > inline_budget
                ):
                    continue
                data = (runner.runs_dir / artifact["path"]).read_bytes()
                inline_budget -= len(data)
                content.append(
                    ImageContent(
                        type="image",
                        mimeType=artifact["mime_type"],
                        data=base64.b64encode(data).decode(),
                    )
                )
        return CallToolResult(
            content=content, isError=state["status"] in ("failed", "submission_unknown")
        )

    def error(exc: Exception) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text=str(exc))], isError=True)

    # Literal supplies an enum to clients, so choosing a workflow needs no discovery tool.
    BlueprintName = Literal[tuple(dict.fromkeys(
        [n for n, b in registry.blueprints.items() if b.capability == "text-to-image"]
        + [a for a, n in registry.aliases.items() if n in registry.blueprints
           and registry.blueprints[n].capability == "text-to-image"]))]
    ImageModel = Literal[tuple(dict.fromkeys(["krea2", "qwen-image-2.1", "kroma-0.3", *[n for n, b in registry.blueprints.items() if b.capability == "text-to-image"]]))]
    EditModel = Literal["qwen-image-2.1", "krea2", "qwen-edit", "krea2-edit", "firered-edit", "kroma-enhance"]
    image_models = {"krea2": "kreation", "qwen-image-2.1": "qwen-image", "kroma-0.3": "kroma"}
    edit_models = {"qwen-image-2.1": "qwen-edit", "krea2": "krea2-edit"}
    Seed = Annotated[int, Field(strict=True, ge=0, le=MAX_SEED)]
    Steps = Annotated[int, Field(strict=True, ge=1)]
    HiddenNone = SkipJsonSchema[None]

    @server.tool(
        description=(
            "Generate images: model=krea2 (Kreation), qwen-image-2.1, or kroma-0.3. "
            "Omit model for Krea 2. blueprint is retained for older clients; use model for new calls. "
            "Return the final images inline, public LAN image "
            "links and display_markdown to include in your final conversational reply, "
            "resolved seeds and execution recipe. Handles workflow preparation, queueing and waiting "
            f"automatically. Default blueprint: {registry.default_blueprint}. {names}. "
            "Optional lora_profile selects a named Krea stack from list_capabilities. "
            "Optional steps overrides the sampler count; resolution accepts WIDTHxHEIGHT "
            "(16–16384 per dimension, multiples of 8). "
            "Omit either unless the user gives a value; the selected workflow keeps its own setting. "
            "Optional request_id makes retries idempotent; reuse it only for the same request."
        )
    )
    async def generate_image(
        prompt: str,
        blueprint: BlueprintName | HiddenNone = None,
        seed: Seed | HiddenNone = None,
        request_id: str | HiddenNone = None,
        model: ImageModel | HiddenNone = None,
        steps: Steps | HiddenNone = None,
        resolution: str | HiddenNone = None,
        lora_profile: str | HiddenNone = None,
    ) -> CallToolResult:
        try:
            if model is not None:
                selected = registry.resolve(image_models.get(model, model))
                if blueprint is not None and registry.resolve(blueprint) != selected:
                    raise ValueError(
                        "model and blueprint select different workflows; use model alone"
                    )
                blueprint = selected
            bp = registry.blueprints[registry.resolve(blueprint or registry.default_blueprint)]
            if bp.capability != "text-to-image":
                raise ValueError("generate_image supports text-to-image only")
            size = resolution_size(resolution)
            return render(
                await runner.generate(
                    prompt,
                    blueprint,
                    seed,
                    request_id,
                    wait_seconds=wait_seconds,
                    size=size,
                    steps=steps,
                    parameters={"lora_profile": lora_profile} if lora_profile is not None else None,
                )
            )
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    @server.tool(
        description=(
            "Recover images from an existing generation after a timeout or pending response. "
            "Never starts another generation. Normally unnecessary: generate_image returns the image."
        )
    )
    async def get_generation(generation_id: str) -> CallToolResult:
        try:
            return render(await runner.get_generation(generation_id, wait_seconds=wait_seconds))
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    @server.tool(
        description="List all available image generation, editing, camera, upscaling and video workflows. "
        "Normally unnecessary: choose the model in generate_image or edit_image. No job is started."
    )
    async def list_capabilities() -> dict:
        return {
            "default_blueprint": registry.default_blueprint,
            "capabilities": [bp.catalog() for bp in registry.blueprints.values()],
            "image_input": "Use upload_image's returned filename, a ComfyUI filename "
            "(append [output] for output files), or a returned image artifact path. "
            "URLs and arbitrary host paths are not accepted.",
        }

    @server.tool(
        description="Upload an image without exposing file bytes to the model. Call with NO "
        "arguments to obtain a short-lived upload_url and curl command template. Use a shell tool "
        "to execute curl --upload-file with the ORIGINAL local file path and this URL; the HTTP "
        "response returns the image filename for edit_image or generate_video. Do not read image "
        "contents, fabricate a replacement image, or convert it to base64 in context. PNG/JPEG/WebP, "
        "32 MiB maximum. Optional image_base64 is deprecated compatibility for programmatic clients."
    )
    async def upload_image(image_base64: str | HiddenNone = None) -> CallToolResult:
        try:
            result = (
                uploads.create_ticket()
                if image_base64 is None
                else await runner.upload_image(image_base64)
            )
            return CallToolResult(content=[TextContent(type="text", text=json.dumps(result))])
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    @server.tool(
        description="Edit an existing image using Qwen Image 2.1 (default) or Krea 2. "
        "Krea 2 uses the native MXFP4 model and required identity adapter for identity preservation "
        "and scene edits. Qwen uses the native MXFP4 Qwen Image 2.1 edit model. image is an uploaded "
        "ComfyUI filename or returned image artifact path. Qwen Edit accepts an ordered list of up to two filenames. "
        "Optional resolution sets WIDTHxHEIGHT; omit it to keep backend defaults. Returns final images. "
        "Optional lora_profile selects a named Krea stack while preserving required edit adapters. "
        "Optional steps overrides the sampler count. Omit it unless the user gives a value; "
        "the selected workflow keeps its own setting. "
        "Reuse request_id on retries; recover pending jobs with get_generation."
    )
    async def edit_image(
        prompt: str,
        image: str | list[str],
        model: EditModel = "qwen-image-2.1",
        seed: Seed | HiddenNone = None,
        request_id: str | HiddenNone = None,
        steps: Steps | HiddenNone = None,
        lora_profile: str | HiddenNone = None,
        resolution: str | HiddenNone = None,
    ) -> CallToolResult:
        try:
            return render(
                await runner.generate(
                    prompt,
                    edit_models.get(model, model),
                    seed,
                    request_id,
                    wait_seconds=wait_seconds,
                    image=image,
                    size=resolution_size(resolution),
                    steps=steps,
                    parameters={"lora_profile": lora_profile} if lora_profile is not None else None,
                )
            )
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    @server.tool(
        description="Generate a video with LTX-2.5 R9700 Stable. Supply prompt only for "
        "text-to-video, or prompt plus image for image-to-video. Saved workflow settings "
        "are preserved. image is an uploaded filename or returned image artifact path. "
        "Returns a video link or a recoverable generation_id. Reuse request_id on retries."
    )
    async def generate_video(
        prompt: str,
        image: str | HiddenNone = None,
        seed: Seed | HiddenNone = None,
        request_id: str | HiddenNone = None,
    ) -> CallToolResult:
        try:
            blueprint = "ltx-image-video" if image is not None else "ltx-text-video"
            return render(
                await runner.generate(
                    prompt, blueprint, seed, request_id, wait_seconds=wait_seconds, image=image
                )
            )
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    WorkflowName = Literal[tuple(registry.blueprints)]

    @server.tool(description="Run any listed image/edit/camera/upscale/video workflow through llama-swap. "
        "Supply image only for image-input workflows. Omit optional controls to keep workflow defaults. "
        "Use upload_image for input transfer, reuse request_id on network retries, recover pending jobs with get_generation.")
    async def run_workflow(
        workflow: WorkflowName,
        prompt: str = "",
        image: str | list[str] | HiddenNone = None,
        seed: Seed | HiddenNone = None,
        request_id: str | HiddenNone = None,
        steps: Steps | HiddenNone = None,
        resolution: str | HiddenNone = None,
        seconds: int | HiddenNone = None,
        yaw: float | HiddenNone = None,
        elevation: float | HiddenNone = None,
        distance: float | HiddenNone = None,
        darkbrush: bool | HiddenNone = None,
        expand_prompt: bool | HiddenNone = None,
        lora_profile: str | HiddenNone = None,
    ) -> CallToolResult:
        try:
            size = resolution_size(resolution)
            parameters = {k: v for k, v in {
                "lora_profile": lora_profile,
                "seconds": seconds, "yaw": yaw, "elevation": elevation,
                "distance": distance, "darkbrush": darkbrush, "expand_prompt": expand_prompt,
            }.items() if v is not None}
            return render(await runner.generate(prompt, workflow, seed, request_id,
                wait_seconds=wait_seconds, image=image, steps=steps, size=size, parameters=parameters))
        except (ValueError, OSError, httpx.HTTPError) as exc:
            return error(exc)

    return server

