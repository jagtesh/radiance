# Image cancellation latency

Cancelled image jobs can now retire their admission, adapter and lane ownership while GPU memory
is parked, without waiting for a restore. Remote provider HTTP waits actively interrupt blocked
socket reads rather than drain the whole response. The cancellation watcher is joined before
the serialized client can be reused. Cancelled work cannot schedule subsequent passes or a new
remote VAE decode. Image HTTP polling is 20 ms and provider cancellation polling is 10 ms.

The whole build and three focused test groups passed. A blocked-provider test cancelled in
5.642 ms and reused its client before the old server handler was released. This proves local
socket release; it does not prove that remote server computation stopped. Production workers
were rolled to the final build and actual running executable hashes matched it.

Three short OpenAI-compatible endpoint probes cancelled image requests configured for 100 steps,
then immediately submitted a small Swift stream. No image was run to completion.

| Image request | Cancel to fresh idle confirmation | Cancel to next LLM first token |
| --- | ---: | ---: |
| 768x768, default adapters | 690 ms | 1370 ms |
| 1024x1536, four variations; cancelled during adapter/activation work | 1037 ms | 4759 ms |
| 1024x1536, no adapters, four variations; cancelled after 4.06 s | 1037 ms | 365 ms |

The middle case had no generation-submission log before cancellation and is not a denoising
measurement. The last case disabled adapters and allowed two additional seconds after observed
GPU activity. The slowest LLM handoff spent 4327 ms in memory arbitration and 365 ms restoring
weights; this remaining handoff cost is distinct from letting the abandoned image finish.

Fresh idle required a non-stale engine report with zero in-flight work. These are polled upper
bounds, including report overhead and any remaining activation hold. A following resident model
can start before the idle report arrives. This small set establishes no universal worst-case
bound. Already-dispatched GPU passes still drain safely; per-layer GPU preemption was not added.

[Sanitized measurements](evidence/2026-11-17/cancel-latency/summary.json) contain only test settings,
latencies and validation outcomes. Raw local receipts remain under
`runtime/audits/2026-11-17/cancel-latency/` and are excluded from publication.
