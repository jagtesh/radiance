# Preview-guided generation with a native Mac critic

**Current quality findings (2026-10-28):** no complete anatomy gate is qualified.
The candidate sweep now includes eyes, pupils, nostrils, torso orientation and
leg connections, beyond digit counts. See [candidate results](ANATOMY_CANDIDATES.md)
for measured successes, misses, the tiny CPU eye helper and deployment limits.
Mandatory production integration remains paused.

This opt-in experiment pauses image sampling at one checkpoint, sends its
denoised estimate to the Mac Pro's native C++/MLX/Metal engine, and resumes the
original noisy state. A defective preview can produce one corrected prompt and
one re-noised continuation. Both completed candidates are reviewed against the
original scene request. Every preview, completed candidate, raw assessment,
failure, seed and timing is retained in a new output directory.

This is inspired by [PreviewDiff](https://arxiv.org/abs/2609.36199), not a
reproduction of its search algorithm or results. There is one checkpoint and
at most two finished candidates. It is not connected to the normal MCP tools,
and the production generation workflows and residency matrix are unchanged.

## Model choice and native compatibility

The selected critic is
[Huihui-Qwen3-VL-8B-Instruct-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen3-VL-8B-Instruct-abliterated),
pinned at `b47a0690b22eaf1d9a63874d967a03781c90f9cf`. The native Mac project at
`/Volumes/Dev/code/dflash-mlx` now supports its 36-layer decoder, three-axis image
positions, 27-layer vision encoder and DeepStack injections from layers 8/16/24.
Language matrices use **MLX affine Q6, group 64**; vision and normalization weights
retain source precision. This is not GGUF Q6_K. There is no DFlash drafter.

`mac-qwen8b-q6.json` selects the prepared native package and its isolated worker.
The converted weights occupy 7.27 GiB. The 8192-token package references those
shards instead of duplicating them. Conversion used one source shard at a time
and removed its own source downloads after conversion.

Native/reference checks covered 94 teacher-forced positions: 93 top-token matches,
mean KL at most 0.00280 per case, and exact per-image vision/DeepStack outputs on
the fixtures. The multi-image batched reference has different BF16 numerics;
the native path matches the reference when both encode images independently.
A complete 1024x1024 image review over the real server/SSH bridge took 6.08 seconds,
with 8.20 GiB peak MLX memory. Its result is retained at
`build/previewdiff/qwen8b-q6-hands-review-01/result.json`.
These checks establish implementation fidelity and integration; anatomy/defect
detection accuracy and score calibration remain unqualified. Q6 has not been
compared with the unquantized checkpoint on a labeled task set.

The original compatibility baseline remains available through `mac-lfm.json`:
`MuXodious/LFM2.5-VL-3B-absolute-heresy` package. Its pinned source revision is
`8093563afeb4471ccd02579fd027cb383cbec7eb`, using native package
`models/lfm25-vl-heresy-native` and binary `build/native/radm-worker-current`.
Its existing weights were not modified. It is not qualified as an anatomy detector.

## Run a stored-image review

From the Radiance repository:

```sh
build/mcp/venv/bin/python -m experiments.previewdiff \
  --critic-config experiments/previewdiff/mac-qwen8b-q6.json \
  --image build/pytorch-validation/kreation.png \
  --prompt 'A ceramic mug on a wooden table next to a window.' \
  --output build/previewdiff/my-image-review
```

The supplied configuration uses SSH and a temporary loopback-only native server
on Mac port 18203. It refuses to start if a native worker is already resident,
and shuts down its own server/worker afterward. It does not change launchd,
existing encoders, tunnels or installed model packages. The existing native API
credential is read and used only on the Mac; it is not copied to Linux or put in
command arguments, reports or logs. Readiness records the package manifest,
native binary hashes and engine revision for isolated instances.

To use an already running native server, set `remote.start_isolated` to `false`
and `remote.port` to its existing port (normally 8001). The configured model must
be present in that server's catalog. The experiment does not stop that server.

Malformed, truncated, timed-out and inconsistent assessments remain errors;
they do not silently become an acceptable verdict or trigger retries. Scores
are model opinions, not calibrated probabilities. `accepted` means only that
the critic returned an acceptable verdict; `needs_review` flags other outcomes.

## Run a sampling experiment

Use the existing PyTorch interpreter, with GPU capacity available for a
standalone generator. This command does not ask llama-swap to evict other models
or enter its generation queues. Do not run a duplicate generator alongside a
fully occupied card. The recorded trial temporarily unloaded only the idle Qwen
image worker and restored it afterward, retaining the Radiance process/cache.

```sh
/code/ComfyUI/.venv/bin/python -m experiments.previewdiff \
  --critic-config experiments/previewdiff/mac-qwen8b-q6.json \
  --workflow-profile deploy/llama-swap/profiles/pytorch-qwen-image.json \
  --prompt 'An adult in a blue jacket holding two open hands toward the camera.' \
  --seed 731 --steps 25 --checkpoint 12 --size 512x512 \
  --output build/previewdiff/my-checkpoint-run
```

Only the existing Kreation and Qwen Image text-to-image compositions are
supported. The adapter is restricted to Euler and the complete simple schedule;
multistep samplers would need their solver history preserved. The prefix stops
at the actual checkpoint sigma, without forcing it to zero. Its noisy output
continues with zero added noise. The callback's denoised estimate is converted
out of model space before VAE decoding. A correction branch starts from that
estimate with a new seed, one step earlier on the same schedule. Flow-model
noise/inverse-noise scaling comes from the installed sampler rather than an
assumed additive-noise formula. This intervention can change identity or pose;
it is not a masked repair.

The original continuation is always retained. Only an explicit defective
preview with issues and a correction permits the additional branch. A final
acceptable candidate ranks first; otherwise the selected candidate is marked
for review. A preview review failure still allows the unchanged continuation,
and is retained in the receipt. Generation failures terminate the bounded run
while preserving completed files. Existing output directories are never replaced.

## Validation: 2026-10-27, Toronto

- Eleven CPU tests pass for schema validation, bounded branching, noisy-state
  versus clean-estimate routing, seed wrap, original-prompt final reviews,
  uncertainty, failure retention, candidate selection and overwrite refusal.
- The installed Euler sampler, schedule slicing and flow scaling pass a
  synthetic CPU-denoiser check at 8-step checkpoints 1/4 and 25-step checkpoints
  12/24. Whole-versus-split maximum absolute error was zero in all four cases;
  re-noised branches were finite. This is not large-checkpoint fidelity evidence.
- The native 3B critic returned usable reviews in 0.76–3.06 seconds in these
  exploratory probes, with reported peak native memory around 2.7 GiB. This
  excludes model/server startup and generator sampling/decoding. A first prompt
  omitted required fields; that failed response is retained. Repeating the
  required output fields in the user instruction produced valid responses.
- It detected a generated mug's count/color mismatch and accepted aligned mug
  and clothed-person examples. It incorrectly accepted an image with two visible
  arms when the scene requested an intentional third arm. These are exploratory
  cases, not a detection benchmark; false acceptance is already demonstrated.
- One real Qwen Image run completed 25 steps with a checkpoint at step 12 and
  two remote critiques, taking 47.78 seconds after generator initialization.
  The 512x512 request produced 1024x1024 decoded images with the existing
  workflow/latent layout. Preview and final image were both marked acceptable,
  so no feedback branch was generated. This validates checkpoint review and
  resumption, not a measured quality gain or GPU correction branch.
- The original image model was restored and the resident Radiance PID remained
  3013188 throughout. The isolated Mac critic was stopped after each probe.

Local raw evidence (ignored build artifacts):

- `build/previewdiff/mug-review-01/result.json` — retained schema failure.
- `build/previewdiff/native-critic-probes-01/result.json` — four reviews, including
  the missed arm-count requirement and complete native timing/memory metadata.
- `build/previewdiff/sampler-cpu-check.json` — sampler mechanics checks.
- `build/previewdiff/qwen-hands-01/` — actual denoised preview, final control,
  prompts, seeds, raw reviews and timings.
- `build/previewdiff/gpu-trial-lifecycle-01.json` — residency preservation and
  restoration evidence.

Checks:

```sh
build/mcp/venv/bin/python -m unittest discover -s tests/inference \
  -p test_preview_search.py -v
/code/ComfyUI/.venv/bin/python -m experiments.previewdiff.check_sampling
```

The remaining quality work is a labeled set of actual generator anatomy defects
and clean controls, comparison between the prepared critics, and measured
correction branches against the retained controls. The selected 8B native Q6
critic is implemented and checked; these quality evaluations remain pending.

## Specialist probes: 2026-10-28

`knowline_probe.py` tests the publisher's choice-token readout using original
BF16 KnowLine-4B-Gen5.5 weights and the installed Mac MLX-VLM reference. It does
not use or modify the native server. Revision:
`779944d2cc8ffa19cef386aee83c83bcb967ade2`. The three weight files matched the
publisher's SHA-256 checksums; the embedded final-norm temperature was preserved.
The optional `--validate-head` cross-check matched selected-label and full-vocab
FP32 projections within 1.91e-6 logits. This is not full cross-backend fidelity
qualification against the publisher's SGLang implementation.

Four fixtures exposed why confidence alone cannot qualify this critic:

- Clean hands, the intermediate preview and a mug: 14 questions, two option
  orders each, all 28 responses correct. These are correlated responses on three
  images, not 28 independent examples.
- A controlled imagegen edit with six manually verified digits on image-left
  and five on image-right: 8 of 10 responses wrong. It selected five digits at
  99.70–99.75% and acceptable anatomy at 91.58–95.05%.
- Separately reported adaptive questions still miscounted fingertips and long
  fingers, but accepted the thumb-plus-five-long-fingers claim at 96.32–97.12%:
  contradictory answers with high confidence. The jacket-color control passed.

Warm full-prefill medians were 2.21 s per question on the initial fixtures and
3.47 s on the larger six-digit fixture. No cross-request KV was reused. Raw
questions, distributions, prompts, image hashes and timing receipts remain under
`build/previewdiff/knowline-probe-01/`; `summary.json` records the limitations.
Only the probe's temporary downloaded BF16 weights were removed afterward,
freeing 9,319,828,224 bytes on the Mac. Existing models were preserved.

`diffdoctor_probe.py` then tested the officially released
[DiffDoctor artifact detector](https://github.com/ali-vilab/DiffDoctor),
revision `8332a2207c9d331686c7cb2175a3903cae7db626`: an 84.59M-parameter
SegFormer MiT-B5 with a one-channel artifact head. The 338,869,510-byte checkpoint
matched its Git LFS SHA-256. The author-pinned Transformers 4.46.3 and OpenCV
preprocessing ran in an isolated dependency directory, with strict state loading,
CPU float32 and four threads. Shared Python environments were unchanged.

It also failed to strongly highlight the six-digit fixture: maximum pixel
sigmoid score 0.115 versus 0.057 for the clean hands. The unfinished preview
reached 0.998. At an illustrative 0.5 threshold, the six-digit image had no
flagged pixels. No production threshold was chosen; pixel scores are not
image-level defect probabilities. Warm forwards took about 2.0–2.1 s on CPU.
Evidence: `build/previewdiff/anatomy-specialist-01/summary.json` and
`diffdoctor-run-02/receipt.json`, with full score maps. The initial incompatible
newer-Transformers load failure is retained separately in the first run log.

These small probes do not establish reliable defect detection, including for
the new image generators. Neither specialist was connected to production tools,
and the mandatory pipeline change remains paused.
