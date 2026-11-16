# Krea two-sampler experiment

Euler → DPM++ 2M continuation is implemented as an optional experiment. In 12 controlled dark-scene renders, neither a 4+4 nor a 5+3 split demonstrated a consistent reduction in shadow texture. The ordinary `krea2` default stays on Euler.

## What was tested

Two prompts (a dim lamp-lit portrait and a stylized 3D character against dark gray walls), two predeclared seeds each, and three conditions: eight Euler evaluations, four Euler + four DPM++ 2M, and five Euler + three DPM++ 2M. All 12 planned renders completed without retry or exclusion. Conditions were interleaved within each prompt/seed pair. Resolution was 768×768. The normal style 1.3 + Identity Edit V2 1.0 stack stayed fixed; Realism was absent. Rebalance was disabled. Conditioning, VAE, weights, seed and the original shifted sigma schedule were unchanged.

The experiment follows the idea of retaining a partially denoised latent across a sampler handoff. The [community discussion](https://www.reddit.com/r/comfyui/comments/1vldqo0/noisy_outputs_in_krea_2_in_comfyui/) does not provide an exact reproducible recipe for its reported improvement. This is an independently chosen Euler/DPM++ experiment, not a reproduction of that person's result. Other published [two-stage implementations](https://github.com/Auryg/Krea-2-Two-Stage-Sampler) can also switch models or resize latents; this experiment does neither.

## Outcome

The splits retain broadly similar composition and alter fine detail, but wall mottling remains. Inspection of the full images and enlarged fixed wall crops did not establish a consistent visual improvement. In a second fixed wall region, descriptive highpass RMS increased in seven of eight split-versus-Euler comparisons (one decreased). This is texture energy, not a calibrated grain measurement, and small framing/brightness changes confound it. It does not justify claiming that grain was removed.

| Condition | Mean HTTP seconds | Images |
|---|---:|---:|
| Euler, 8 steps | 6.660 | 4 |
| Euler 4 + DPM++ 2M 4 | 6.691 | 4 |
| Euler 5 + DPM++ 2M 3 | 6.739 | 4 |

The small differences do not establish a performance penalty. Both splits use eight denoiser evaluations. Timing runs overlapped host test activity, so these are descriptive observations, not a dedicated throughput benchmark.

## How to try it

MCP: choose `model: "krea2-dual"`, supply the prompt, and start with 8 steps. The preset uses the normal no-Realism profile and switches halfway through the existing schedule (4 + 4 at 8 steps). The tool description identifies this as experimental and for text-only generation. It does not change `krea2`'s default.

Native `/v1/images/generations`: use `model: "krea2", sampler: "euler_dpmpp_2m"`, optionally with `sampler_switch_step` equal to the number of Euler evaluations. The total `steps` includes both stages; it is not the step count per stage. The default boundary is floor(total/2), and at least three finishing steps must remain. Omit `scheduler`. Edits, reference-guided generation and other models are refused for this experiment.

The same latent continues on the same card, without fresh noise, an intermediate VAE round trip, a second model, a second worker or an adapter change. Solver history is reset at the boundary. DPM++ 2M uses the flow model's clean estimate `x - sigma*v` and the standard [k-diffusion recurrence](https://github.com/crowsonkb/k-diffusion/blob/master/k_diffusion/sampling.py). The existing preview buffer holds the previous clean estimate; no new persistent GPU buffer is allocated.

## Validation

Validation receipts are retained below. A known Euler request reproduced its pre-change PNG byte for byte after the implementation was loaded. Direct AMD GPU fixtures check history reset, the multistep correction, the zero-sigma finish, unchanged Euler behavior, allocation guards and read-only inputs. Host tests cover request validation, the driver's unchanged sigma sequence and handoff indices, the reference recurrence, and CPU/reference agreement. The broad test run exposed the CPU schema mismatch and an extra CPU BF16 rounding before repaint; both were fixed rather than waived.

The full tree was rebuilt, configuration checked, and production workers restarted. The MCP model enum and tool description advertise `krea2-dual`. A real MCP generation through that preset reproduced the native 4+4 PNG byte for byte ([receipt](evidence/2026-11-16/krea-dual-sampler/mcp-parity.json)). Ordinary Euler also retained its pre-change PNG exactly.

The five directly affected CTest targets passed, the final direct GPU gate passed all four fixtures, and `avx_check` passed CPU/reference checks across scalar, AVX and AVX2 (AVX512 is unavailable on this CPU). The 178-entry broad fast run had three skips and initially exposed six schema-related failures; all six passed after the CPU corrections. One additional target, `halo_emu_paged`, exceeded its 120-second aggregate deadline twice. An extended single run ended with SIGTERM before completion; it is not counted as passed. The same final binary was then run through **all 36 declared kernel rows**, with its existing name filter and unchanged assertions: **202 cases passed, zero numerical failures**, recorded in [batch coverage](evidence/2026-11-16/krea-dual-sampler/halo-rows/summary.json). The aggregate CTest timeout remains a test-runner limitation; no timeout or assertion was weakened.

Evidence and image receipts were archived before removing completed temporary workspaces. Unrelated working-tree changes were preserved.

## Evidence

[All requests, images and receipts](evidence/2026-11-16/krea-dual-sampler/manifest-archive.json), [timings](evidence/2026-11-16/krea-dual-sampler/timings.json), [Euler parity](evidence/2026-11-16/krea-dual-sampler/euler-parity.json), [GPU gate](evidence/2026-11-16/krea-dual-sampler/gpu-gate.json).

[Full comparison](evidence/2026-11-16/krea-dual-sampler/comparison.png) · [Enlarged wall crops](evidence/2026-11-16/krea-dual-sampler/wall-crops.png)

The enlarged crops use Lanczos resizing for display; original PNGs remain available for pixel inspection. This small screen does not rule out a better combination of solvers, schedules or handoff points, and does not qualify identity edits or image references.
