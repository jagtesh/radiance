# Native Mac encoder routing, 2026-11-10

The active router returned HTTP 200 for authenticated `GET /v1/models` and
HTTP 404 for authenticated `POST /encode`. The test loaded the configured
API key in process. The four direct Mac `/health` responses identified distinct
MLX encoder services. Each direct `/encode` rejected a one-byte binary request
with HTTP 400 and `Truncated length prefix`.

| Encoder identity | Staged router path | Live Mac upstream |
| --- | --- | --- |
| `qwen_image` | `/encode/qwen_image` | `192.0.2.249:8199/encode` |
| `flux2` | `/encode/flux2` | `192.0.2.249:8200/encode` |
| `krea2` | `/encode/krea2` | `192.0.2.249:8201/encode` |
| `moss` | `/encode/moss` | `192.0.2.249:8202/encode` |

The Mac encoder contract uses binary metadata and safetensors framing. Its
`/encode` metadata carries the prompts, ordered images and conditioning flags.
The endpoint's listening port identifies the encoder. The Qwen Image health
response reported text artifact SHA256
`d3a6131dfba2f78edc8ba84f235b08dcbf59c730b5024940b902b6a5c821b4cf`.
Krea reported
`5d21024338e79c64a4c314664d3cee2bc423abc07d404abc43cde43fa22bec4c`.

The staged router registers `POST /encode/{encoder}` behind its API-key
middleware. It selects a configured origin, rewrites the path to `/encode`,
and forwards the binary body. The checked-in Qwen and Krea C++ adapter
settings now use the corresponding named paths.

- `python3 scripts/build-llama-swap.py --check` verified the patch against
  the pinned upstream revision `f803258d1c538d3374827d436f2ca90ddcd85d9e`.
- `go test ./internal/config ./internal/server -count=1` passed for the
  reviewed source, including encoder selection, invalid configuration,
  authentication, missing and unknown identities, credential stripping,
  binary round-trip, and the existing VAE proxy behavior.
- An isolated Go router handler loaded the staged YAML and forwarded the
  malformed request to each live Mac encoder. All four returned HTTP 400
  `Truncated length prefix`, stopping before inference.
- C++ host tests passed with the checked-in adapter configs and loopback mocks.
  Qwen passed 1,114 checks across 11 cases. Krea passed 78 across 9 cases.
  The opt-in live inference cases were skipped.

The routing patch and config are staged in source. Activation on the public
router, real public conditioning for each identity, and full generation/edit
parity remain pending. This work did not install a router binary, change the
active router config, restart services or invoke GPU inference.
