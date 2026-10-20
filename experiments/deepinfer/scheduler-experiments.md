# Scheduler experiments

All controls are opt-in environment variables read at scheduler initialization. Unset variables preserve defaults. Restart the server between cases; retain `--num-speculative-tokens 7` and the same model/drafter so the trained eight-row proposal shape remains unchanged. Root coordinates all GPU execution sequentially.

## Opportunity 4: proposal shape versus verification depth

Sweep `RADIANCE_EXP_VERIFY_PREFIX=0,1,3,7`. The block drafter still generates its configured proposal block; scheduler `set_draft`, speculative planning and look-ahead expectations retain only the first N proposals. Zero measures the cost of generating unused proposals, so compare it separately with ordinary speculation disabled. Invalid values are logged and ignored; only block drafters enable this hook. Compare output tokens/s, per-request latency, verification acceptance, and drafted/accepted tokens from server metrics. This is a fixed-depth experiment, not a learned confidence policy.

## Opportunity 3: exact draft-state persistence alternative

Set `RADIANCE_EXP_PREFIX_NO_REFILL=1` to disable admission's 2,048-token draft reconstruction backoff. Full legal target prefix/checkpoint reuse remains enabled. Existing hole tracking refuses draft queries until the required window has naturally filled with valid context. This is a concrete safe ablation, **not an implementation of exact draft-state caching**. Exact snapshots require new prefix-cache ownership, serialization and eviction handling; merely lifting the cap and declaring the old window valid is incorrect.

Use a shared prompt longer than twice the window, first cold and then an extended second turn, at max concurrency one. Record TTFT, total latency, target cached tokens and `draft_refill_tokens`/`draft_refills`. Continue generation beyond the window if testing reactivation; a short completion measures the latency saved and speculation sacrificed. Separate this from the context-trim experiment.

## Opportunity 6: calibrated prefill chunk budget

Set `RADIANCE_EXP_PREFILL_BUDGET_MS` and `RADIANCE_EXP_PREFILL_NS_PER_TOKEN`; optionally set `RADIANCE_EXP_PREFILL_NS_PER_TOKEN_CONTEXT`. Both coefficients are nanoseconds; the latter is per token per context token. Predict one chunk's cost as `tokens * (ns_per_token + ns_per_token_context * prompt_target_length)`. Choose the largest budget-limited chunk, with at least one geometry quantum for progress. Existing checkpoint, quantum and token-budget clamps still apply. Coefficients must be finite and positive (optional context defaults zero); no token coefficient disables the experiment with a warning.

Calibrate from cold long-prompt baseline prefill time at fixed context and fixed execution mode: `ns_per_token = prefill_ms * 1e6 / prompt_tokens`. This coarse conservative starting model includes framework overhead and does not claim fitted attention scaling. Use two or more context lengths to estimate the nonnegative context coefficient if enough measurements exist. Sweep target budgets relative to baseline chunk time (half and quarter). Shared and dedicated mode require separate calibration. This is a **per-chunk estimate**, not a whole-batch deadline or GPU compute reservation. Record actual TTFT, inter-token latency under mixed arrivals, and aggregate throughput. Do not describe this as the unpublished production DeepInfer scheduler.

## Opportunity 2: obsolete context pass trimming

Set `RADIANCE_EXP_DFLASH_CONTEXT_TRIM=1`. Skip an entire drafter context pass only when every live entry ends at least one drafter window before its prompt end. Mixed batches execute the original full pass if any live entry needs it; no row compaction occurs, preserving positional tapped-hidden-state indexing. Skipped passes do not advance draft KV watermarks. The first later needed chunk and final window execute normally. Measure cold TTFT and instrumented draft context pass count/time. Compare short prompts (no expected skip), long prompts and mixed lengths. Existing opt-in engine timing instrumentation is maintained by the other experiment agent.

## Host validation

`tests/sched_test.cpp` adds verification-prefix depths 0/1/3/7, legal chunk boundaries and progress under a calibrated budget, safe no-refill behavior, and obsolete-pass trimming. Run the existing complete scheduler host test executable with experimental environment variables unset; each test manages its own environment. GPU numerical/output correctness and real concurrency performance remain required before adoption.
