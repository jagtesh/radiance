# Native media restoration, 2026-11-10

The previous deployment used `build/rebased-gpu` with `RAD_WITH_FFMPEG=OFF`, disabling media decoding despite the Swift and AMD Qwen archives carrying trained vision encoders. A production base64 PNG request reproduced HTTP501 with the misleading missing-encoder error. Rebuilt with `RAD_WITH_FFMPEG=ON`, froze matched ABI37 engine/plugins, migrated20DF16profiles, and restarted the authorized router/backend. The packaging helper now rejects text-only Swift builds and unresolved FFmpeg libraries. Missing-decoder errors are distinguished from absent encoders.

| Public model | Input | Live result | Receipt |
|---|---|---|---|
| radiance-swift | Base64 PNG | HTTP200, Red | [after](after.json) |
| radiance-swift | Base64 H264MP4 | HTTP200, Red | [video](radiance-swift-video.json) |
| radiance-qwen-amd | Base64 PNG | HTTP200, Red | [image](radiance-qwen-amd-image.json) |
| radiance-qwen-amd | Base64 H264MP4 | HTTP200, Red | [video](radiance-qwen-amd-video.json) |

The fixtures are repository-owned solid-red files in tests/data/media. These checks establish functioning native input routes and a simple visual result, not general visual accuracy or performance. Media CPU tests include eleven image formats, nine video formats, and audio decoding (545340checks/54cases). Server suite536359checks/196cases passes, including regression coverage for misleading missing-encoder errors. Logs, model metadata, configure/linkage receipts and packaging-guard rejection are saved here.

Audio: the Swift/AMD Qwen archives contain no trained audio encoder; native audio is unavailable with these weights. The user explicitly rejected transcription as a substitute and instructed dropping audio when native support cannot be implemented. The uncommitted transcription prototype, its isolated environment and its downloaded weights were removed; nothing was deployed.

Glimmer: the original text/DFlash archive omitted its separately downloaded perception encoder. This is separate from FFmpeg decoding. Native image integration was paused by explicit user request; [the handoff](../../docs/GLIMMER-RADIANCE.md) records findings and remaining work. No Glimmer vision claim is established by these receipts.
