# Qwen3.8-27B IQ4R-L-V4 (upstream's container)

Upstream Radiance's published stock container, `StillDeadcode/qwen3.8-27b-iqr-v4`
(`qwen3.8-27b-iq4r-l-v4.rad`, 17.4 GiB, DFlash2 drafter trained at an 8-row block). Not served:
the test file for the comparison with upstream in `experiments/swift-iq4r/`.

The container was deleted on 2026-12-01 to free disk. To compare against upstream again:
`hf download StillDeadcode/qwen3.8-27b-iqr-v4 qwen3.8-27b-iq4r-l-v4.rad --local-dir models/qwen3.8-27b-iq4r-l`
