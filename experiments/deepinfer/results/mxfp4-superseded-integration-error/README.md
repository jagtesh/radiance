# Invalid serving integration attempt

The fused path rejected the first live M=1 step with RAD_E_SHAPE. Native fixture parity does not validate model tensor metadata integration. The runner also incorrectly treated native SSE error+empty-final streams as successful requests; therefore the zero-output fused summaries in this directory are invalid, regardless of their old `ok` field. They must not enter throughput or correctness comparisons. Error logs and partial measurements are preserved. The coordinator was stopped through service-restoring cleanup. Corrected serving measurements belong in `../mxfp4`.

Port 18080 was unavailable during the first preflight (no listener remained); the actual attempt used port 18081.
