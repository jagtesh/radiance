# Default GPU snapshot promotion validation

C1/TP1, full configured context 114656 and 11264 MiB reserve. Existing production architecture/kernel plugins. Snapshot caching requires no environment flags. One serving run per case; timings are exploratory.

- Prefix requests: {'requests': 5, 'all_successful': True, 'prompt_hashes_equal': True, 'token_arrays_equal': True}.
- Warm first-token latency: 674.52 → 50.92 ms.
- Warm generation time: 1712.48 → 1714.57 ms.
- Total throughput including cold request: 46.62 → 56.90 tok/s.
- Alternating conversations preserve per-kind output tokens: True.
- Moving checkpoint output parity against the prior matched baseline: {'requests': 4, 'all_successful': True, 'prompt_hashes_equal': True, 'token_arrays_equal': True}.

`validation.json` saves real restore positions/slots, snapshot bytes and memory-budget lines. Raw requests, binary hashes, invocation flags, logs and host state remain beside this report. Regression logs and deployment health are in `validation/`.
