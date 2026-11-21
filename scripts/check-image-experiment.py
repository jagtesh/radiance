#!/usr/bin/env python3
"""Exercise Phase 1 through the configured manager and print a JSON qualification receipt."""
import argparse
import base64
import hashlib
import io
import ipaddress
import json
import os
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import manager_client

EXPERIMENTS = "/v1/experiments"
TEST_STORE = EXPERIMENTS + "/test-store"
TEST_RUN_HEADER = "X-Radiance-Experiment-Test-Run"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def pixel_signature(png):
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        rgba = im.convert("RGBA")
        return rgba.size, hashlib.sha256(str(rgba.size).encode() + rgba.tobytes()).hexdigest()


def pixel_hash(png):
    return pixel_signature(png)[1]


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Manager:
    def __init__(self, address, key, test_run):
        self.address = address.rstrip("/")
        self.test_run = test_run
        self.opener = build_opener(ProxyHandler({}), NoRedirects())
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = "Bearer " + key

    def request(self, path, data=None, *, binary=False):
        headers = self.headers.copy()
        if path == EXPERIMENTS or path.startswith(EXPERIMENTS + "/"):
            if path != TEST_STORE and not path.startswith(TEST_STORE + "/"):
                path = TEST_STORE + path[len(EXPERIMENTS):]
            headers[TEST_RUN_HEADER] = self.test_run
        req = Request(self.address + path, headers=headers,
                      data=None if data is None else json.dumps(data).encode())
        try:
            with self.opener.open(req, timeout=900) as response:
                payload = response.read()
        except HTTPError as exc:
            raise RuntimeError(f"{req.get_method()} {path}: "
                               f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}") from exc
        return payload if binary else json.loads(payload)


@contextmanager
def temporary_test_store(config):
    path = config.get("manager", "experiment-store", "runtime/manager/experiments")
    require(path, "experiment-store is disabled in the manager configuration")
    runs = config.resolve(path) / ".test-runs"
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not runs.is_symlink(), f"test store parent is a symlink: {runs}")
    test_run = uuid.uuid4().hex
    directory = runs / test_run
    directory.mkdir(mode=0o700)
    try:
        yield test_run
    finally:
        shutil.rmtree(directory)


def qualify(manager, args):
    root = EXPERIMENTS
    prompt = "a red ceramic teapot on a white table"
    glass = prompt.replace("ceramic", "glass")
    settings = dict(model="krea2", stack=args.profile, seed=args.seed, size=args.size, steps=args.steps)
    receipt = {"trees": [], "checks": {}}

    def create(text):
        tree = manager.request(root, dict(settings, prompt=text, idempotency_key=uuid.uuid4().hex))
        receipt["trees"].append(tree["id"])
        return tree

    def mutate(tree, action, **edits):
        return manager.request(f"{root}/{tree['id']}/{action}",
                               dict(expected_revision=tree["head"], idempotency_key=uuid.uuid4().hex, **edits))

    def preview(tree):
        return pixel_hash(manager.request(tree["revisions"][-1]["preview"], binary=True))

    baseline = create(prompt)
    tree_path = f"{root}/{baseline['id']}"
    # During this ordinary generation the experiment has a published checkpoint and holds no lane.
    ordinary = manager.request("/v1/images/generations", dict(model="krea2", loras=baseline["revisions"][0]["settings"]["adapters"],
        prompt=prompt, seed=args.seed, size=args.size, steps=args.steps, output_format="png"))
    ordinary_size, ordinary_hash = pixel_signature(
        base64.b64decode(ordinary["data"][0]["b64_json"], validate=True))
    require(ordinary["size"] == "x".join(map(str, ordinary_size)),
            f"ordinary generation reported {ordinary['size']} for PNG dimensions {ordinary_size}")
    reference = manager.request(tree_path + "/reference", {"expected_revision": baseline["head"]})
    for _ in range(args.steps):
        baseline = mutate(baseline, "advance")
    actual_size, actual = pixel_signature(manager.request(baseline["revisions"][-1]["preview"], binary=True))
    require(actual_size == ordinary_size,
            f"bounded final dimensions {actual_size} differ from ordinary {ordinary_size} in {tree_path}")
    require(actual == ordinary_hash, f"final image diverged from ordinary generation in {tree_path}")
    reference_size, reference_final = pixel_signature(
        base64.b64decode(reference["final_preview_b64"], validate=True))
    require(actual_size == reference_size,
            f"bounded final dimensions {actual_size} differ from reference {reference_size} in {tree_path}")
    require(actual == reference_final, f"uninterrupted reference final diverged in {tree_path}")
    bounded = [r["tensor_digest"] for r in baseline["revisions"] if r["action"] == "advance"]
    expected = reference["tensor_digests"]
    require(len(bounded) == args.steps and all(bounded) and bounded == expected,
            f"continuation hashes differ in {tree_path}")
    receipt["checks"]["uninterrupted"] = {"size": actual_size, "pixel_sha256": actual, "tensor_digests": bounded,
        "boundaries": [{k: r[k] for k in ("id", "step", "measurements") if k in r} for r in baseline["revisions"]]}

    # Compare the restart at every boundary with a separate tree using the same settings.
    restarted = mutate(baseline, "restart", prompt=glass)
    fresh = create(glass)
    require(preview(restarted) == preview(fresh), "restarted seed preview differs from fresh generation")
    for _ in range(args.steps):
        restarted, fresh = mutate(restarted, "advance"), mutate(fresh, "advance")
        require(preview(restarted) == preview(fresh), "restarted trajectory diverged")
    receipt["checks"]["restart_final_pixel_sha256"] = preview(fresh)

    edited = create(prompt)
    edited = mutate(edited, "advance")
    before_edit = preview(edited)
    edited = mutate(edited, "advance", prompt=glass)
    require(before_edit == pixel_hash(manager.request(baseline["revisions"][1]["preview"], binary=True)),
            "the pre-edit boundary differs from the baseline")
    require(edited["revisions"][-1]["tensor_digest"] != bounded[1],
            "the new conditioning produced the same next boundary as the baseline")
    receipt["checks"]["prompt_change"] = {"first_changed_step": 2, "tree": edited["id"]}

    # Two independent replays use the same mask and proposal. Check the before artifact again
    # after publication and compare against the unmodified baseline at the following boundary.
    delta = {"seed": args.seed + 1, "strength": 0.65, "grain": 3,
             "mask": {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5, "feather": 0.12}}
    interventions = []
    at = max(1, args.steps // 2)
    for _ in range(2):
        tree = create(prompt)
        for _step in range(at):
            tree = mutate(tree, "advance")
        source = tree["revisions"][-1]
        before = preview(tree)
        proposal = manager.request(f"{root}/{tree['id']}/noise-preview",
                                   {"expected_revision": tree["head"], "noise": delta})
        require(all(pixel_hash(base64.b64decode(proposal[k], validate=True))
                    for k in ("preview_b64", "mask_b64")), "invalid noise proposal")
        tree = mutate(tree, "advance", noise=delta)
        require(pixel_hash(manager.request(source["preview"], binary=True)) == before,
                "applying an intervention changed the before image")
        interventions.append((preview(tree), tree["revisions"][-1]["tensor_digest"]))
    require(interventions[0] == interventions[1] and interventions[0][1] != bounded[at],
            "noise intervention failed to replay or had no effect")
    receipt["checks"]["intervention"] = {"step": at + 1, "pixel_sha256": interventions[0][0],
                                         "tensor_digest": interventions[0][1]}

    finished = baseline["revisions"][-1]
    proposal = manager.request(tree_path + "/noise-preview", {"expected_revision": finished["id"], "noise": delta})
    require(proposal["step"] == args.steps and proposal["steps"] == args.steps,
            "noise preview did not use the final baseline checkpoint")
    refined = mutate(baseline, "continue", noise=delta)
    replay = mutate(baseline, "fork", noise=delta)
    first, replayed = refined["revisions"][-1], replay["revisions"][-1]
    require(first["step"] == args.steps + 1 and first["total_steps"] == args.steps
            and first["preview_kind"] == "refined_image", "incorrect refinement metadata")
    require(first["tensor_digest"] != bounded[-1], "first refinement left the latent unchanged")
    require(first["tensor_digest"] == replayed["tensor_digest"] and preview(refined) == preview(replay),
            "refinement did not replay from the same checkpoint with the same settings")
    refined_again = manager.request(tree_path + "/continue", {
        "expected_revision": first["id"], "idempotency_key": uuid.uuid4().hex,
    })
    second = refined_again["revisions"][-1]
    require(second["step"] == args.steps + 2 and second["parent"] == first["id"]
            and second["tensor_digest"] != first["tensor_digest"],
            "could not advance again from a refined checkpoint")
    receipt["checks"]["refinement"] = {
        "steps": [first["step"], second["step"]],
        "tensor_digests": [first["tensor_digest"], second["tensor_digest"]],
        "replayed": True,
    }
    return receipt


def qualify_detail(manager, args):
    """Exercise the live worker and layer store using a soft mask with a hole."""
    from PIL import Image, ImageChops, ImageDraw

    def pixels(data):
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGBA")

    def png(image):
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    tree = manager.request(EXPERIMENTS, dict(model="krea2", stack=args.profile, seed=args.seed,
        prompt="a ceramic teapot with small blue flowers painted on its side",
        size=args.size, steps=args.steps, idempotency_key=uuid.uuid4().hex))
    tree_path = f"{EXPERIMENTS}/{tree['id']}"
    for _ in range(tree["revisions"][0]["total_steps"]):
        tree = manager.request(tree_path + "/continue", dict(expected_revision=tree["head"],
            idempotency_key=uuid.uuid4().hex))
    revision = tree["revisions"][-1]
    detail_path = tree_path + "/detail/" + revision["id"]
    state = manager.request(detail_path)
    base_png = manager.request(revision["preview"], binary=True)
    base = pixels(base_png)
    require(state["version"] == 0 and not state["layers"], "new detail stack must be empty")
    x, y = base.width // 3, base.height // 3
    w, h = min(192, base.width // 3), min(160, base.height // 3)
    mask = Image.new("L", (w, h))
    draw = ImageDraw.Draw(mask)
    for inset, alpha in ((0, 48), (3, 128), (6, 255)):
        draw.ellipse((inset, inset, w-1-inset, h-1-inset), fill=alpha)
    draw.ellipse((w//3, h//3, w//2, h//2), fill=0)
    selection = dict(x=x, y=y, width=w, height=h, mask_b64=base64.b64encode(png(mask)).decode())

    def view(step, version=0, **kw):
        start = time.monotonic()
        result = manager.request(detail_path + "/preview", dict(expected_version=version,
            selection=selection, step=step, **kw))
        proposal = result["preview"]
        require(proposal["step"] == step, "worker returned the wrong detail step")
        patch = manager.request(proposal["patch"], binary=True)
        return proposal, pixels(patch), round(1000 * (time.monotonic()-start), 1)

    def edit(action, **changes):
        nonlocal state
        state = manager.request(detail_path + "/" + action, dict(expected_version=state["version"],
            idempotency_key=uuid.uuid4().hex, **changes))

    def exported():
        return pixels(manager.request(detail_path + "/export", {"expected_version":state["version"]}, binary=True))

    first, patch1, first_ms = view(1)
    second, patch2, next_ms = view(2)
    again, cached, cached_ms = view(1)
    evaluations = [p["denoiser_evaluations"] for p in (first, second, again)]
    require(evaluations == [1, 1, 0], f"expected one new pass per step and a cache hit: {evaluations}")
    require(cached.tobytes() == patch1.tobytes(), "scrubbing back changed a preview")
    require(patch1.size == (w,h) and patch2.size == (w,h), "worker patch is in the wrong coordinates")
    edit("apply", preview_id=second["id"])
    require(len(state["layers"]) == 1, "Apply must save exactly one layer")
    layer = state["layers"][0]["id"]
    expected = base.copy()
    expected.alpha_composite(patch2, dest=(x,y))
    result = exported()
    require(result.tobytes() == expected.tobytes(), "export and displayed preview differ")
    changed = ImageChops.difference(base.convert("RGB"), result.convert("RGB"))
    require(changed.getbbox(), "local denoising left all pixels unchanged")
    unselected = Image.new("L",base.size,255)
    unselected.paste(mask.point(lambda a: 0 if a else 255),(x,y))
    require(not Image.composite(changed, Image.new("RGB",base.size), unselected).getbbox(),
            "detail refinement changed pixels outside the painted mask")
    edit("toggle", layer_id=layer, visible=False)
    require(exported().tobytes() == base.tobytes(), "hiding the layer did not restore the source")
    edit("toggle", layer_id=layer, visible=True)
    require(exported().tobytes() == result.tobytes(), "restoring a layer changed its pixels")
    require(manager.request(detail_path)["version"] == state["version"], "saved layer stack not readable")
    updated, _, _ = view(1, state["version"], layer_id=layer)
    edit("apply", preview_id=updated["id"])
    require(len(state["layers"]) == 1 and state["layers"][0]["id"] == layer, "edit duplicated layer")
    # A second pass samples the visible lower layer. Editing a lower layer later
    # must keep the upper pixels until the user explicitly updates that input.
    upper, _, _ = view(1, state["version"])
    edit("apply", preview_id=upper["id"])
    upper_layer = state["layers"][-1]["id"]
    require(upper_layer != layer and len(state["layers"]) == 2, "second pass was not independent")
    stack_png = exported().tobytes()
    edit("reorder", layer_ids=[upper_layer,layer])
    edit("reorder", layer_ids=[layer,upper_layer])
    require(exported().tobytes() == stack_png, "round-trip reordering changed either layer")
    edit("toggle", layer_id=layer, visible=False)
    edit("rebase", layer_id=upper_layer)
    require(state["layers"][-1]["id"] == upper_layer, "updating from below replaced the layer")
    edit("delete", layer_id=upper_layer)
    edit("delete", layer_id=layer)
    require(not state["layers"] and exported().tobytes() == base.tobytes(), "delete changed the baseline")
    require(manager.request(revision["preview"], binary=True) == base_png, "base revision was modified")
    latest_tree = manager.request(tree_path)
    require(latest_tree["head"] == revision["id"] and len(latest_tree["revisions"]) == len(tree["revisions"]),
            "refining a layer changed the generation tree")
    return {"tree":tree["id"], "revision":revision["id"], "output_pixels":base.size, "mask_pixels":[w,h],
            "preview_request_and_patch_ms":{"first":first_ms,"incremental":next_ms,"cached":cached_ms},
            "denoiser_evaluations":evaluations, "pixel_preservation":True, "saved_preview_matches_export":True}


def benchmark_detail(manager, receipt, key):
    lab = manager_client.ROOT / "manager" / "tests" / "lab"
    benchmark = lab / "benchmark-detail.js"
    workspace = manager.request(f"{EXPERIMENTS}/workspaces", {
        "name": "Detail benchmark", "idempotency_key": uuid.uuid4().hex,
    })
    manager.request(f"{EXPERIMENTS}/workspaces/{workspace['id']}/trees", {
        "tree_id": receipt["tree"], "idempotency_key": uuid.uuid4().hex,
    })
    payload = dict(address=manager.address, key=key, testRun=manager.test_run,
                   tree=receipt["tree"], revision=receipt["revision"],
                   workspace=workspace["id"])
    env = os.environ.copy()
    env.pop("RADIANCE_API_KEY", None)
    try:
        run = subprocess.run(
            ["node", str(benchmark)], cwd=lab, input=json.dumps(payload),
            env=env, text=True, capture_output=True, timeout=1200, check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError("the detail benchmark requires Node.js") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("detail browser benchmark timed out after 20 minutes") from error
    if run.returncode:
        reason = run.stderr.strip()
        if key:
            reason = reason.replace(key, "[redacted]")
        raise RuntimeError(f"detail browser benchmark failed: {reason[-2000:]}")
    return json.loads(run.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=manager_client.ROOT / "radiance.conf",
                        help="settings file used by the local manager")
    parser.add_argument("--manager", default="http://127.0.0.1:8000",
                        help="manager URL on this host's loopback interface")
    parser.add_argument("--key-file", type=Path, help="manager API key file, or set RADIANCE_API_KEY")
    parser.add_argument("--detail", action="store_true", help="qualify localized refinement and layer editing")
    parser.add_argument("--detail-benchmark", action="store_true",
                        help="qualify detail and measure slider-to-visible latency in Chromium")
    parser.add_argument("--profile", default="base")
    parser.add_argument("--size", default="768x768")
    parser.add_argument("--steps", type=int, choices=range(2, 33), default=4, metavar="2..32")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**53 - 1:
        parser.error("seed must be between 0 and 2^53 - 2")
    try:
        url = urlsplit(args.manager)
        loopback = ipaddress.ip_address(url.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if (not loopback or url.scheme not in {"http", "https"} or url.path.strip("/") or
            url.query or url.fragment or url.username or url.password):
        parser.error("--manager must be an HTTP(S) loopback URL, such as http://127.0.0.1:8000")
    try:
        config = manager_client.Conf(args.config)
    except OSError as error:
        parser.error(str(error))
    key = os.getenv("RADIANCE_API_KEY", "")
    if args.key_file:
        try:
            key = config.api_key(args.key_file)
        except manager_client.ManagerError as error:
            parser.error(str(error))
    start = time.monotonic()
    with temporary_test_store(config) as test_run:
        manager = Manager(args.manager, key, test_run)
        # A manager that predates test stores cannot serve this endpoint.
        probe = manager.request(EXPERIMENTS)
        require(probe.get("test_run") == test_run, "manager did not confirm the isolated test store")
        receipt = qualify_detail(manager, args) if args.detail or args.detail_benchmark else qualify(manager, args)
        if args.detail_benchmark:
            receipt["slider_to_visible"] = benchmark_detail(manager, receipt, key)
        receipt["test_run"] = test_run
    receipt["elapsed_seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
