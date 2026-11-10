# Native Radiance Qwen Image 2.1 migration plan

Status: native migration in progress; production route is not switched.

Implementation direction updated by user instruction: one persistent Mac HTTP app
serves both MLX text/vision and MPS FP16 VAE, loading both models once during app
setup. Handlers use async I/O with request-owned mutable state and shared weights;
there is no explicit Mac application concurrency cap. The native local path uses
C++ HTTP adapters only, with no local Python bridge or SSH VAE subprocess.
Historical SSH observations below describe the baseline, not the target transport.
See `deploy/macpro/README.md` for the implemented components and outstanding gates.

Start with Qwen Image 2.1 generation and reference-image editing. Replace its local
Python/ComfyUI execution path with native Radiance C++, while initially running
text/vision encoding and VAE encoding/decoding on remote services through explicit,
pluggable C++ adapters. Keep the public API and model IDs stable.

This is a model-by-model migration. It does not include migrating FireRed, Flux2,
Krea, video, or audio, or changing their deployments.

## 1. Interpretations and non-negotiable requirements

The request says “impossible to simply replace the adapter with a 'local' adapter.”
This plan interprets that as **possible to replace**, consistent with the requested
pluggable abstraction. Remote and local implementations must satisfy the same
semantic contract. Selecting either requires explicit configuration; neither can
silently fall back to the other.

1. **All local request execution is native.** HTTP handling, upload decoding,
   reference preparation, adapter calls, tensor validation and transfers, DiT
   conditioning, denoising, sampling, output serialization, queuing, cancellation,
   memory accounting, and cache management run in C++/native libraries. No Python
   interpreter, PyTorch, ComfyUI, Python subprocess, or Python RPC bridge exists in
   the production local Qwen execution path.
2. **Remote encoding is the initial production configuration.** Text encoding
   includes the vision conditioning needed for reference editing. VAE reference
   encoding and final-image decoding also happen across the wire. Do not load
   their unused weights or allocate their execution graphs on the local GPU.
3. **Local adapters are genuinely interchangeable implementations.** Implement and
   test the native local implementations behind the same interfaces; configuring
   them requires the correct model artifacts, tokenizers/processors, device and
   execution settings. They must not call a Python implementation internally.
4. **“100% C++” applies to the local Radiance execution path.** Preserve the
   existing Mac Pro text/vision and VAE offload behind native C++ client adapters.
   Remote services are external providers; their current implementation language
   does not block this migration. Do not require rewriting the Mac services or
   moving their compute back onto the AMD GPU. Replacing their internals with C++
   would require a separate scope decision. Report this boundary accurately: a
   native local engine using the existing Mac services is not a claim that all
   software on both machines is C++.
5. **Keep request semantics and quality.** No speed claim may depend on silently
   dropping reference images, reducing steps/resolution, replacing the checkpoint,
   changing quantization, truncating conditioning, or weakening the sampler.
6. **Explicit admission and errors.** Park for transient capacity, honor client
   cancellation, and never replay a generation whose execution may have begun.
   Distinguish invalid inputs, incompatible artifacts and actual provider failures
   from temporary contention.

## 2. Current implementation and the starting gap


### Verified configured llama-swap request path

The systemd unit uses `build/llama-swap/active.yaml` with config watching disabled.
That active configuration launches:

```text
POST /v1/images/generations, model=qwen-image
POST /v1/images/edits, model=qwen-edit
    -> llama-swap
    -> build/llama-swap/modes/shared/cauto/qwen-{image,edit}.json
    -> python -m inference_service (kind=pytorch)
    -> inference_service.pytorch_worker
    -> workflows.qwen_image / workflows.qwen_edit
    -> models.qwen_image_2_1.QwenImage2_1
```

The standalone native `qwenimage21` plugin is a migration candidate, not the
implementation selected by these active router entries.

| Operation in this configured request path | Execution location | Evidence |
| --- | --- | --- |
| Upload decoding, reference resize/preparation and orchestration | Local Python worker | `workflows/qwen_edit.py`, installed `prepare_qwen_image21_images` helper. |
| Text and reference vision conditioning | Mac Pro | Installed `qwen_remote_encoder` calls `127.0.0.1:8199/encode`; `qwen-mac-encoder-tunnel.service` forwards that port to the Mac Pro. |
| Reference-image VAE encoding | Mac Pro | Reference preparation calls `MacVAE.encode`; the resolved worker profiles configure the SSH Mac VAE command. |
| DiT conditioning-prefix operations and denoising/sampling | Local AMD/PyTorch model path | The worker loads the Quark DiT and calls its local sampler. |
| Final VAE decoding | Mac Pro | Workflow `engine.decode` invokes `VAEDecode` with the `MacVAE` object, which delegates to the remote `decode` operation. |
| Final PNG/base64 serialization | Local Python worker | `torch_runtime.png_base64`. |

This verification follows the active YAML, its exact generated profiles and the
called implementation. It is configuration/source evidence, not a new live
request trace: the read-only localhost `/running` probe was blocked by this side
conversation's sandbox. Do not claim runtime backend/device proof from it.

The migration replaces the local Python rows above and their transport clients
with C++; it preserves the existing Mac compute placement.


These observations come from source inspection, not native GPU qualification:

| Area | Existing implementation | Migration implication |
| --- | --- | --- |
| Public image API | `core/server/images.cpp` implements native generations/edits and reference uploads. | Reuse the native API; qualify compatibility with the currently served Python endpoints. |
| Image execution | `core/gen/` owns conditioning, denoising, decoding, lanes and tickets. | Extend the native driver rather than introduce a second image scheduler. |
| Native Qwen architecture | `arch/qwenimage21/qwenimage21.cpp` declares text/vision, VAE, DiT and cached conditioning-prefix operations. Its conditioning pass currently executes the encoders internally. | Add explicit external-conditioning and external-VAE paths. Changing an HTTP launcher alone is insufficient. |
| Native model recipes | `data/recipes/qwen-image-2.1-{bf16,fp8}.recipe` exist. | Neither recipe proves compatibility with the deployed Quark MXFP4 checkpoint or native packed FP4 execution. |
| Current workflow | `inference_service/workflows/qwen_edit.py` and `qwen_image.py` call Python model operations; edits use reference-derived geometry and currently request reference resolution 512. | Preserve the actual served behavior before offering additional native settings. |
| Current conditioning | `inference_service/models/qwen_image_2_1.py` and the installed `qwen_remote_encoder` extension prepare references and request remote text/vision conditioning. | Capture exact tensor and preprocessing contracts, including how reference slots replace vision features. |
| Current VAE | `inference_service/mac_aux.py` launches the Mac Pro VAE worker over SSH with a framed tensor protocol; both reference encoding and final decoding are remote. | Replace the local Python transport wrapper with a C++ adapter while preserving the existing Mac service and tensor contract. |
| Reference handling | Current Qwen edit workflow accepts up to 16 references; every reference contributes conditioning and VAE latents, in input order. | Preserve this contract. Native examples describe different capacity profiles; investigate and qualify actual limits instead of inheriting example values. |

The native plugin's comments and recipes are useful implementation pointers.
They are not proof that its graph, dimensions, tokenizer, checkpoint mapping or
output matches the current deployed model. Verify those against actual artifacts.

## 3. Target execution flow

```text
Client: generations / edits
              |
Native Radiance API, validation, cancellation and admission
              |
Native reference preparation: order, orientation, resize, alpha, geometry
              |
              +--> ConditioningAdapter --> existing Mac Pro text/vision service
              |                         or native local conditioning implementation
              |
              +--> VaeAdapter.encode --> existing Mac Pro VAE service
                                        or native local VAE implementation
              |
Validated conditioning features + ordered normalized reference latents
              |
Native Qwen DiT prefix construction/cache, sampler and denoising on AMD GPU
              |
VaeAdapter.decode --> existing Mac Pro VAE service or native local implementation
              |
Native output encoding and HTTP response
```

The remote text and VAE operations may overlap when their inputs are ready and
the remote resource policy admits both. Do not assume that concurrency is faster
on a shared Mac GPU. Make it measurable and configurable.

The diagram describes execution ownership, not a requirement to retain a GPU
lane while doing network work. Use a bounded preparation stage, account for host
and remote resources, then admit ready work to the local GPU safely. Avoid
holding scheduler/engine locks across remote calls.

## 4. Adapter abstraction

Use separate conditioning and VAE interfaces so either provider can be selected
independently. Keep the transport implementation outside the DiT architecture.
The following signatures illustrate ownership and semantics; finalize concrete
types after capturing the real model contract.

```cpp
struct ConditioningAdapter {
    virtual ProviderDescriptor describe() const = 0;
    virtual Result<Conditioning> encode(
        const ConditioningInput&, const RequestContext&) = 0;
    virtual ~ConditioningAdapter() = default;
};

struct VaeAdapter {
    virtual ProviderDescriptor describe() const = 0;
    virtual Result<std::vector<ReferenceLatent>> encode(
        const std::vector<PreparedReference>&, const RequestContext&) = 0;
    virtual Result<DecodedImage> decode(
        const ImageLatent&, const DecodeOptions&, const RequestContext&) = 0;
    virtual ~VaeAdapter() = default;
};
```

An asynchronous implementation or bounded executor may be preferable to blocking
methods. The required properties are explicit ownership, cancellation, bounded
memory and no blocking of the GPU step loop.

### Shared contract

- Provider descriptors declare protocol/contract versions, model identity and
  artifact fingerprints, tokenizer/template/processor revisions, backend identity,
  supported operations, dtypes, shapes, latent channels and normalization,
  compression factors, supported image/reference geometry and execution capacity.
- Conditioning results describe positive/negative branches, required features,
  token/slot alignment, masks, sequence boundaries and positional metadata. Specify
  the exact feature extraction point relative to normalization and `txt_in`.
  Returning an arbitrary “embedding” tensor is not a sufficient contract.
- Reference latents retain reference IDs, input order, original/prepared sizes,
  latent grid sizes, layout and normalization identity. Validate the vision-slot
  versus latent-grid relationship before admitting the job.
- Returned storage is owned or retained until transfers complete. No pointer to
  temporary RPC buffers may escape into a scheduled pass. Define CPU staging,
  pinned buffers, device transfers, synchronization and cleanup explicitly.
- Provider failures return structured errors with operation and request IDs.
  Avoid logging prompts, source images, tensors or credentials by default.
- Results from two providers are interchangeable only after descriptor and
  tensor-contract validation. Matching vector width alone is insufficient.

### Remote implementations

Implement native C++ clients for the existing Mac Pro conditioning, VAE encoding
and VAE decoding services. Preserve their current binary tensor protocols first;
add a versioned compatibility layer only where needed. Rewriting the remote model
implementations is outside this migration. A transport/API improvement on the Mac
must preserve its current compute backend and model behavior unless separately
qualified.
The deployed VAE SSH/stdin transport and HTTP text endpoint are different existing
transports; do not pretend that a new URL is already available for both.

Require explicit endpoint URLs, authentication references, transport settings,
provider/model fingerprints and resource policies. Support persistent connections
and bounded concurrency. Configure connection, operation and idle deadlines
separately; distinguish queue waiting from execution time. No short hidden queue
expiry or automatic local fallback.

Use binary tensor payloads rather than JSON lists or base64 for internal tensors.
Document dtype, endianness, layout, dimensions, byte lengths and framing. Validate
length arithmetic, finite values where required, payload budgets and protocol
versions before allocating or copying. Preserve the baseline precision unless a
separate precision experiment passes qualification.

Cancellation propagates to remote work where supported. Otherwise mark the work
abandoned, discard its result safely and retain resource accounting until it has
actually settled. Safe retries must be operation-specific: use idempotency/job IDs
or retry only after proof that the operation was not accepted. Never blindly retry
a timed-out POST or a generation.

Record the actual Mac provider's model identities, capabilities and backend
versions during qualification. Do not infer its compute backend merely from the
Python entrypoint or move its weights to the AMD host. A future rewrite of the
remote implementation is an independent project, not a completion gate here.

### Local implementations

Use native Radiance text/vision and VAE operations where compatible, behind the
same contracts as the remote adapters. Configure weights, tokenizer/processor
assets, precision, device and memory policy explicitly. Their implementations may
share native operations with a future remote backend, but no remote rewrite is
required to build or select local adapters.

Provider selection happens through a factory at startup; generation code depends
only on the interfaces. A provider change must invalidate incompatible caches and
take effect through a controlled lifecycle transition, never halfway through an
active request. Supporting local adapters does not make them the initial default.

## 5. Configuration proposal

Use a versioned, file-based configuration. This is a proposed schema, not an
existing API; example addresses and fingerprint strings are placeholders.

```json
{
  "schema_version": 1,
  "model": {
    "architecture": "qwenimage21",
    "dit_weights": "/models/qwen-image-2.1/dit.rad",
    "artifact_manifest": "/models/qwen-image-2.1/manifest.json"
  },
  "adapters": {
    "conditioning": {
      "provider": "remote",
      "url": "http://encoder-host:8199/encode",
      "contract": "qwen-image-2.1-conditioning-v1",
      "expected_model_fingerprint": "REQUIRED_VERIFIED_FINGERPRINT",
      "transport_profile": "encoder-lan"
    },
    "vae": {
      "provider": "remote",
      "url": "http://vae-host:REQUIRED_PORT/PROPOSED_VAE_API",
      "contract": "qwen-image-2.1-vae-v1",
      "expected_model_fingerprint": "REQUIRED_VERIFIED_FINGERPRINT",
      "transport_profile": "vae-lan"
    }
  },
  "reference_images": {
    "resolution": 512,
    "max_count": 16
  }
}
```

The final transport profile must spell out authentication lookup, deadlines,
concurrency and request/response byte budgets; do not rely on unexplained compiled
constants. Validate reference limits against both provider support and the local
DiT's admitted memory capacity.

The equivalent local provider block supplies native-compatible weights and assets,
not a remote URL:

```json
{
  "provider": "local",
  "weights": "/models/qwen-image-2.1/encoder.rad",
  "artifact_manifest": "/models/qwen-image-2.1/encoder-manifest.json",
  "tokenizer": "/models/qwen-image-2.1/tokenizer/",
  "processor": "/models/qwen-image-2.1/processor.json",
  "device": "CONFIGURED_NATIVE_DEVICE",
  "precision": "VERIFIED_ARTIFACT_PRECISION"
}
```

Use operation-appropriate local settings: the VAE needs its own weights and
normalization metadata, not tokenizer assets. Reject missing or conflicting
settings. Remote mode does not require local encoder/VAE weight paths; local mode
does not require remote URLs. Provide a validation command that reports resolved
providers and artifact identities without loading weights or revealing secrets.

## 6. Reference editing and API parity

Preserve both `qwen-image` generation and `qwen-edit` editing routes and aliases.
Keep existing request defaults, accepted overrides, completed-image response
format, seed reporting, cancellation and waiting semantics. Test JSON `images`
and `images[]`, repeated multipart `image[]` and supported aliases through the
actual router, not just a direct backend.

Native preprocessing must reproduce the current behavior for EXIF orientation,
RGB/RGBA handling, alpha compositing for the vision encoder, VAE pixel channels,
resize interpolation, aspect ratio, rounding to required multiples and output
geometry derived from the first reference. Identify any alpha loss already
introduced by the existing upload path before calling it the compatibility target.
Correctness improvements must be labeled separately from parity changes.

Every reference contributes its required vision/text conditioning and its own VAE
latent, in order. Cover 1, 2, several and the configured maximum reference count,
including different sizes/aspect ratios and duplicate images. If 16 references
cannot fit, report a measured capacity constraint or stage preparation safely;
never silently use fewer references or shrink them below the requested policy.

Text/vision and VAE preprocessing must agree on geometry and slot alignment.
Do not independently resize the same reference differently on two providers.
Define ownership of normalization and preprocessing so neither is applied twice.

Inpainting/masks and extra native API controls are not silently introduced as part
of the switch. Preserve the currently served contract; qualify additional features
in a separate change if requested.

## 7. Native engine integration

1. Establish the external feature boundary for the Qwen plugin and extend the
   native request/batch representation with owned conditioning and latent inputs.
   Review any public/plugin ABI change explicitly and rebuild matched components.
2. Split encoder/VAE graph declaration and weight loading from the DiT execution
   path. An external-provider deployment must start with DiT-only artifacts and
   must not require unused local encoder or VAE tensors to satisfy initialization.
3. Preserve native DiT conditioning-prefix construction and reuse. Import the
   validated features and reference latents at the correct boundary; do not rerun
   the local vision tower, language model or VAE after remote preparation.
4. Keep sampling, schedules, noise generation, guidance, step order, reference
   placement and latent normalization compatible with the baseline. Capture actual
   per-step sigmas and initial noise rather than assuming that equal seed numbers
   imply equal RNG streams across frameworks.
5. Separate remote decode from the GPU execution loop. Make lane/buffer lifetime
   explicit so a slow decoder cannot corrupt reused latents or pin unnecessary
   GPU capacity. Keep the HTTP request alive until decode and response delivery
   complete, and clean up correctly on cancellation.
6. Integrate preparation queues, adapter concurrency and local GPU admission with
   existing memory leases. Account for source images, staging tensors, reference
   latents, DiT prefix state, temporary workspace and pending decode payloads.
7. Bound caches by configured bytes and lifecycle. Cache identity includes model,
   provider and artifact versions, prompt/template settings, reference hashes and
   order, preprocessing, dtype and VAE normalization. No reuse across incompatible
   provider or precision changes. Verify actual hit/miss behavior in benchmarks.

Keep remote dependencies outside the denoising hot path: prepare once per request
or verified cache hit, then perform all local denoising steps without encoder RPCs.

## 8. Implementation phases and exit gates

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| 0. Baseline and artifact audit | Current request fixtures, weight hashes, exact model graph/quantization identities, provider versions and phase timings. | Reproducible generation and multi-reference edit receipts; all mismatches and unknowns listed. |
| 1. Contracts and preprocessing | Typed C++ adapter interfaces, validated configuration, native image preparation and binary tensor contract. | Host tests cover order, geometry, normalization, malformed tensors, cancellation and provider incompatibility. |
| 2. Adapter implementations | Native C++ clients for the existing Mac services and native local conditioning/VAE providers, independently selectable. | Existing Mac offload remains usable; captured fixture tensors match the agreed contract; remote/local comparisons pass declared numerical and semantic gates. No remote implementation rewrite is required. |
| 3. External-input DiT path | DiT-only loader/artifact support, imported conditioning/reference latents, native scheduling/sampling and adapter-driven decode. | Real AMD generation and edits complete without a local Python process or unused local encoder/VAE residency. |
| 4. Correctness and quality | Full fixture matrix, intermediate comparisons, natural production step counts and quality review. | Predeclared tolerances pass; no material reference-order, identity, composition, prompt adherence or output-quality regression. |
| 5. Performance qualification | Cold/warm/cache and contention measurements with the same models, inputs and settings. | Measured results justify promotion; no improvement claim based on omitted work, changed precision or favorable-only fixtures. |
| 6. Controlled deployment | Matched native bundle, staged profiles, rollback configuration and public-route validation. | Authorized activation succeeds; real API, concurrency, cancellation, waiting and coexistence tests pass. |
| 7. Remove old Qwen dependency | Retire Qwen's Python worker path after consumers migrate. | Actual consumers use the native route and rollback period is complete. Do not remove shared Python/ComfyUI dependencies required by other workflows. |

Do not begin broad kernel optimization until an identifiable native path is
correct. If Phase 0 reveals a checkpoint/graph mismatch, resolve it before wiring
the similarly named native architecture into production.

## 9. Correctness and quality validation

Capture baseline artifacts before implementation changes. Use the same model
revision, tokenizer/template, prompt, reference bytes/order, dimensions, steps,
guidance, schedules, precision and provider identities. Separate two experiments:

- **Execution migration:** hold model tensors and effective arithmetic constant
  where possible. A different weight format must demonstrate an equivalent mapping.
- **Quantization/backend change:** evaluate any FP8 or native MXFP4 substitution
  separately. A faster differently quantized model is not execution parity.

Fixtures should include text-only generation; one-image edits; two-image subject
composition; identity and style references; swapped reference order; mixed aspect
ratios; RGBA inputs; repeated references; long/empty-negative prompts; supported
guidance settings; and near-capacity requests. Include representative real images,
not only colored shapes. Exercise the configured maximum reference count with
appropriately budgeted fixtures.

Compare preprocessing outputs, token/slot metadata, conditioning tensors,
normalized reference latents, initial noise, selected denoising steps/final latent,
VAE outputs and final images. Define tolerances before judging candidates. Use
exact checks for bytes/metadata where appropriate and measured floating-point
error for numerical stages. Bit-identical final pixels are not assumed across
different arithmetic backends; any permitted deviation must still pass quality
review. “100% native” refers to execution ownership, not an invented pixel-parity
guarantee.

Review outputs blind where practical for prompt adherence, all-reference use,
identity preservation, composition, text rendering, alpha behavior and artifacts.
Treat material quality regression as a failure even if average numerical error or
speed looks favorable. Record failures, uncertain cases and untested combinations.

## 10. Performance measurement

Report this breakdown for each comparable scenario:

| Measurement | Required distinction |
| --- | --- |
| Queue/admission wait | Separate from actual execution and model startup. |
| Cold startup | Model loading, compilation/capture, remote readiness and connections. |
| Reference preparation | Decode, orientation, resize and tensor staging. |
| Conditioning | Remote queue, transport, text/vision compute and returned tensor copies. |
| Reference VAE encode | Remote queue, transport and encode compute, per image and total. |
| DiT prefix preparation | Construction and actual prefix/cache reuse. |
| Denoising | GPU execution and total step-loop wall time at identical step counts. |
| VAE decode/output | Transfer, remote decode, image encoding and response serialization. |
| Whole request | Wall latency, throughput and tail latency; report cold and warm separately. |
| Resources | Host/GPU peaks, transfers, provider residency and cache occupancy. |

Use synchronized GPU events or native tracing for GPU work, with separate wall
timers for network and queue phases. Include repeated warm runs, cache hits and
misses, different reference counts/resolutions, sequential requests, parallel
requests and coexistence with Swift. Report sample counts, distributions and
slowest request, not just the best run.

No image-performance conclusion comes from the 5,000-token/512-token text decode
screen: use image-specific workloads and actual production schedules. A one-step
edit is a plumbing smoke test, not quality or throughput qualification.

## 11. Operational verification and rollout

- Ship a frozen engine/plugin/kernel bundle with source revision, artifact hashes,
  build/backend settings and adapter protocol versions. Keep model identities and
  weight formats explicit in receipts.
- Demonstrate the native route from real router requests, process trees, executable
  identities, loaded libraries and profiler traces. No local Python dependency or
  Python fallback may be required on the local host. Record the Mac provider's
  identities and protocols separately; its existing Python service entrypoints are
  allowed external dependencies, not local execution or silent fallback.
- Test disconnect while parked, during remote preparation, during denoising and
  during decode. Verify no abandoned work is replayed and reservations return.
- Exercise provider unavailability, malformed responses, wrong weights, restart,
  mismatched versions, duplicate operation IDs and interrupted transfers. Fail
  clearly without routing a request silently to another provider.
- Validate both direct-native and public-router JSON/multipart requests, aliases,
  generation, multiple references and simultaneous consumers.
- Preserve resident workloads while developing. Stage changes and use isolated
  test ports; obtain activation authorization for the actual implementation turn.
  Writing this plan does not authorize a restart, unload or deployment.
- Save rollback profiles pointing to the existing Qwen implementation. Drain
  before switching ownership; do not send a partly executed request to rollback.
  Keep current serving artifacts until the native path is accepted.

## 12. Completion checklist

- [ ] Exact deployed checkpoint/graph and quantization compatibility established.
- [ ] Native C++ generation and ordered multi-reference editing work through the public API.
- [ ] Native preprocessing reproduces the agreed reference behavior.
- [ ] Remote text/vision encoding, reference VAE encoding and final VAE decoding work through typed C++ adapters.
- [ ] Existing Mac Pro text/vision and VAE services remain the default remote providers and are verified through the new native clients; no remote rewrite is required.
- [ ] Local native adapters can be selected by configuration with verified weights/assets, without changing generation code.
- [ ] Remote mode loads no unused local text/vision/VAE weights or execution graphs.
- [ ] No local Python/ComfyUI execution or fallback is present in the qualified Radiance path; the external Mac service boundary is documented.
- [ ] All references reach conditioning and latent construction; no silent truncation.
- [ ] Numerical, semantic, API and quality gates pass with receipts.
- [ ] Cold/warm, cache, contention, memory and coexistence results are documented.
- [ ] Cancellation, waiting, provider errors and resource cleanup are validated.
- [ ] Authorized rollout, rollback and actual consumer migration are verified.

## Original request

> My feeling is to write a plan to start with switching over Qwen Image 2.1. Ensuring 100% execution takes place in C++, including reference image editing operations, and VAE/text encoding happens across the wire (use a pluggable adapter abstraction for them, so it is impossible to simply replace the adapter with a 'local' adapter for local inference, of course will need to configure the adapter with the correct paths to weights, and the remote adapter with the correct URL and an other settings). Save this plan as RADIANCE_QWEN_IMAGE.md
