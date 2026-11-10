# API reference and waiting validation, 2026-11-10

Implementation: `da2acd43`; additional FireRed/Flux2 wiring and deployment:
`92179809`; public JSON content-type fix: `49d630ae` (build patch pinned by hash).
The live source and final router/native binaries are identified by hash in
`live-processes-final.json` and the matched build receipts. The final native
context-resize fix is committed in `2219b683`.

| Check | Result | Evidence |
| --- | --- | --- |
| Python HTTP/workflow/worker suite | 99 tests passed | `python-tests.log` |
| Native server API | 536,381 checks / 198 cases passed | `server-test.log` |
| Native image API | 274 checks / 14 cases passed, media decoder enabled | `images-test.log` |
| Native scheduler | 63,319 checks / 208 cases passed | `sched-test.log` |
| Native configuration | 2,967 checks / 74 cases passed | `config-test.log` |
| Router | Full short suite and `go test -race -count=1 ./internal/...` passed | `router-build-test.log`, `router-build-receipt.json` |
| JSON edits through router | Both `images` and `images[]` preserved | `router-json-edits-test.log` |
| Real public GPU KV contention | Second uncapped call remained parked for 2s; first stream cancellation freed its 120,064-token reservation; second returned 200 `WAIT_OK`; final reservation zero | `live-kv-parking.json` |
| Real public overlap with spare capacity | Both calls admitted; short call completed while long stream remained active; reservations zero after cleanup | `live-overlap-spare-capacity.json` |

The optional upstream `staticcheck` command was unavailable; the upstream Makefile
ignores that command's absence. Compilation, functional tests, and race tests ran.
Native admission/scheduler tests use deterministic fakes; GPU contention is
separately covered by the live receipt above. Waiting does not weaken KV/output
reservation or introduce any output/reasoning cap.

`live-image-edits.json` records actual public HTTP status, reference count,
request form, elapsed time (including cold load where applicable), decoded output
size, and output filename. The Qwen/FireRed probes use one sampling step to test
the complete API/conditioning path quickly; these are **not image quality or speed
benchmarks**. Flux2 uses its ordinary four-step schedule. Unit tests separately
pin the ordered image-to-conditioning and reference-latent handoff.

`live-image-edits-before-json-router-fix.json` retains the actual initial failure:
JSON image edits were rejected by the router's multipart-only content-type guard,
while multipart Qwen and Flux2 requests succeeded. The final receipt supersedes
that result after the guard fix; do not report the initial JSON failures as current.

Use `live-image-probe.py` to repeat the real edits; it reads the router credential
from the active local config without recording it. `live-native-wait-probe.py`
requires Swift already warmed, discovers its private loopback endpoint from
`/running`, runs only its own long stream, then cancels that stream to release its
reservation. The second request deliberately omits `max_tokens`.

The full API forms, switches, and remaining real transport/model constraints are
in [the API guide](../../docs/API_REFERENCES_AND_WAITING.md).

Final live image results (all HTTP 200):

| Model / request | References | Actual output | Time including any cold load |
| --- | --- | --- | --- |
| Qwen JSON `images[]` | 2 | 512x512 | 19.57s |
| Qwen multipart `images[]` | 2 | 512x512 | 5.89s |
| FireRed JSON `images` | 3 | 1024x1024 | 112.38s |
| Flux2 multipart `image[]` | 2 | 512x512 | 21.30s |
| Flux2 JSON `images`, explicit `size=768x512` | 2 | **768x512** | 6.39s |

`live-resolution.json` and `live-resolution-probe.py` pin the requested-versus-actual
non-square canvas check. The 512x512 results above describe those test cases only.
Qwen and FireRed currently reject explicit size overrides; their reference-aspect
canvas preprocessing is an existing adapter restriction documented in the API guide.
The test suite explicitly checks that supported sizes are honored and unsupported
ones produce 400 `unsupported_parameter` rather than a silently substituted size.

The final live context-resize probe also passed: it parked an uncapped request
while draining, changed context to 1,024 after canceling only its own long stream,
and received HTTP 200 `RESIZE_OK`. It then restored the original 262,144-token
context with zero outstanding reservations. See `live-resize-wait.json`; the
reproducible probe restores policy in a `finally` block. No KV entries were
explicitly evicted. The final Swift endpoint is warmed and ready.
