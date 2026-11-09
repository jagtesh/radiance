# Prompt-length sweep with 2,000 generated tokens

User request:
> Try a 2000 to 10000 token prompt

Output-length correction:
> no, do not restrict the generations to just 512 tokens, thats too little. perhaps 2000 tokens.

This extends the ABI37 R9700 comparison to nominal 2K, 5K and 10K input lengths.
Each of the four earlier workloads (code, reasoning, JSON copying, source copying)
is tested three times at each input length, with 2,000 generated tokens per measured
request. `ignore_eos: true` holds the full output length for throughput measurement;
this is not a completed-answer quality test. A separate 128-token warmup is excluded.
The initial interrupted 512-token attempt is retained under `excluded-512-aborted/`
and excluded from all comparisons.

Both modes use the same rebased engine, Swift MXFP4/DFlash2 model archive, plugins,
FP8 KV, 32K context bound, 2,048-token prefill chunks, one normal request slot and
one unused critic slot, default RAM token embeddings, and no prefix caching. The
GPU is exclusive. The reference material is repeated to grow prompts, so this is a
controlled synthetic length sweep, not a collection of unrelated natural documents.
The tasks/instructions and actual rendered prompt text are retained verbatim in
suite files and each run's `measurements/prompts.json`.

The CPU-first policy still scans at most 4,096 earlier starting positions per lookup;
a 10K prompt does not make it search the entire prompt. Generation throughput counts
all committed output tokens over full speculative rounds. Client throughput also
includes prefill. Client TTFT and server prompt timing are reported separately.

Results are recorded after both matched runs complete.
