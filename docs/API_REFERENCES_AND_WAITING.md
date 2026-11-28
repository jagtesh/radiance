# Reference images and waiting requests

Implemented 2026-11-10. Image editing uses `POST /v1/images/edits`.
OpenAI's multipart spelling is repeated `image[]`; Radiance also accepts repeated
`image`, `images`, and `images[]`. Reference order is preserved. Each uploaded file
must be PNG, JPEG, or WebP. Scalar form fields must not repeat.

```sh
curl "$BASE/v1/images/edits" -H "Authorization: Bearer $KEY" \
  -F model=qwen-edit -F 'prompt=Combine the subjects of picture 1 and picture 2' \
  -F 'image[]=@first.png' -F 'image[]=@second.png'
```

JSON accepts `images` (and the same aliases) containing base64 data URLs or
objects such as `{"image_url":"data:image/png;base64,..."}`. The Python workflow
service does not fetch remote URLs or resolve OpenAI file IDs. Example:

```json
{
  "model": "qwen-edit",
  "prompt": "Combine the subjects of picture 1 and picture 2",
  "images": [
    {"image_url": "data:image/png;base64,FIRST_IMAGE_BASE64"},
    {"image_url": "data:image/png;base64,SECOND_IMAGE_BASE64"}
  ]
}
```

| Workflow | Reference handling |
| --- | --- |
| `qwen-edit` | Up to 16; every image reaches both Qwen vision conditioning and reference latents; explicit `size` sets the output canvas; automatic sizing follows the first reference. |
| `firered-edit` | Up to 3; the three native Qwen Edit Plus image inputs carry all references; explicit `size` sets the output canvas; automatic sizing follows the first reference. |
| `flux2` | Both generation and editing endpoints; each image adds its own VAE reference latent, in order. No model count cap is imposed by this adapter; upload and memory budgets still apply. |
| Krea identity edit | One image (the picture to edit) or two, in order: the scene, then the person or object to place in it. A third returns a clear 400. |
| Native image engine | Enforces the loaded plugin's `max_refs`. |

`qwen-edit`, `firered-edit`, and `flux2` honor explicit `size: "WIDTHxHEIGHT"`
within the configured dimension/pixel budget. Qwen dimensions follow its native
32-pixel grid; FireRed follows its 16-pixel grid. Qwen aligns its first reference
with the requested canvas before conditioning; FireRed sizes its sampling canvas
independently from the reference-conditioning frames. All references retain their
aspect ratio: uniform resizing and **black letterboxing** replace stretching or
cropping, including the intermediate Qwen/FireRed vision and VAE preparation.

Omitting `size` or using `auto` preserves automatic reference-aspect sizing
(about 512² pixels for Qwen, about 1024² for FireRed, rounded to the model grid).
Those defaults do not prevent requesting another output canvas. See the
[explicit-size validation](../results/edit-output-size-20261110/live-results.json).

The Python service retains its **32 MiB + 128 KiB total request body budget**,
shared across references. This is a deployment upload budget, not a per-reference
allowance. Chat vision continues to use multiple `image_url` parts in message
`content`, as in the OpenAI chat API; this change concerns image edits.

## Capacity and lifecycle behavior

| Layer | Default behavior |
| --- | --- |
| llama-swap per-model concurrency | Park before admission/loading stream when all model slots are reserved. Resume in arrival order for that model after capacity returns. |
| llama-swap global concurrency, if configured | Wait on a cancellation-aware semaphore. |
| Router model loads/swaps | Keep unserved requests queued while conflicting active requests finish or a model loads. Unserved callers survive explicit unload/reload reconciliation. |
| Python workflow queue | Bound parsed jobs to `1 + max_waiting`; overflow waits before its body is parsed. `overflow_policy: wait`, `wait_timeout: 0` waits until cancellation. |
| Python worker profile/LoRA reload | Check worker readiness after acquiring the execution lock, so another job's temporary reload does not cause an early 503. |
| Native HTTP admission | `--admission-policy fair` (default) waits for an unfinished-request slot. |
| Native text KV capacity | Wait before registering any sequence until the whole request batch fits and draining has ended. Full prompt/output/lookahead reservation is preserved. |

An automatic output allowance is resolved again against current context and
speculative lookahead at native admission, so a request queued before a cache
resize does not carry an obsolete reservation. Explicit output/policy caps remain
upper bounds and are never expanded. Generation already in progress keeps its
admitted allowance.

Canceling a parked HTTP request removes it without starting inference. No request
whose inference may have started is automatically replayed. Model load failures,
invalid inputs, requests that cannot fit an idle engine, real worker failures,
explicit execution/body deadlines, and process shutdown still produce errors.
A server restart cannot resume connections owned by the old process. Transport
body-memory protection, socket/backlog bounds and real-time websocket session
limits remain separate safety constraints; this does not promise infinite HTTP
connections or hide those failures.

The default `fair` policy accepts the legacy spelling `wait`. Set `admission-policy` in a model's
section to select its behavior. The HTTP admission queue retains arrival order. Within the text
scheduler a smaller request may use spare capacity while an earlier request waits. After
`preempt-wait-ms`, later arrivals wait for the older request to obtain capacity. Requests keep
their full histories and retain the scheduler's existing priority classes.

Opt-in legacy rejection remains available with native `--admission-policy reject`
and Python `queue.overflow_policy: reject`. A positive Python `wait_timeout` is an
explicit finite queue deadline. Production workflow profiles use zero. Execution
and body deadlines remain distinct from queue waiting.

Reapply file policy after regenerating mode profiles:

```sh
python3 scripts/configure-request-waiting.py --runtime runtime/releases/request-wait-final-abi37-20261110
```

The router is unpatched upstream llama-swap (deploy/llama-swap/README.md). It routes
`/v1/images/edits` as multipart only; send a JSON edit with `images` to
`/upstream/<model>/v1/images/edits`.

Sources: [OpenAI image edits](https://developers.openai.com/api/reference/resources/images/methods/edit),
[FireRed native reference count](https://github.com/FireRedTeam/FireRed-Image-Edit/blob/main/agent/image_tools.py),
[Flux2 Klein model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B).
Tests and deployment receipts: [work history and validation summary](../TASKS.md#2026-11-10).
