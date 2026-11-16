# Request cancellation while waiting for memory

The 22:42 request was aborted by its client after about 19 seconds, but its restore claim was
still granted at 21.46 seconds. Another request waited 42.77 seconds for Krea to finish, with
43.59 seconds TTFT. These motivated request-lifetime ownership of runtime memory claims.

Protocol 11 adds `CLAIM_REQUEST`, distinct from independent startup/carve claims. The engine
marks restore, KV-growth and runtime LoRA claims as request-owned. The manager captures worker
PID, arrival/deadline and HTTP-demand generation before queueing arbitration. After the final
lease disappears, active and queued claims are refused as `request_cancelled`; a later request
cannot revive the previous generation. A surviving request retains the shared restore. Waits
are interruptible, peer yields are cleared and cancelled waits do not receive grants. Already
issued park copies may finish safely without the abandoned arbiter waiting for their result.
A granted restore transaction finishes before DONE so no phantom committing reservation is left.

Upstream connection tasks now have abort-on-drop ownership before response headers arrive as
well as during the body stream, and independently watch the disconnect signal. The disconnect
notification is registered before checking its flag, closing a missed-wakeup race. Cancelled
LoRA restore claims retain the parked stack and return cancellation instead of recomposing on
the CPU. Native image handlers also check disconnect before acquiring adapters and submitting.

This cancels request processing, not the shared worker process. GPU operations and already
issued restore/park transactions finish at safe boundaries. Durable MCP background jobs keep
their backend lease as their existing API promises; a normal MCP pending response is not an
instruction to cancel that job.

Validation: whole-tree builds passed. All six selected CTest groups passed: manager protocol,
golden contract, engine agent, image endpoint, server and complete Rust workspace. The final
engine-only rerun also passed all five groups. New end-to-end cases confirm cancellation of
active and queued memory waits before the busy peer finishes, no grant/committing residue,
released HTTP leases/yields, and preservation of shared demand. A C++ test verifies that restore
claims are request-bound while startup claims remain independent. Contract tests verify the new
wire verb and version on both sides.

Production was restarted with protocol 11 and Swift loaded to ready. After the final whole build,
Swift was rolled to the final engine. Both running executable hashes match the build. A native
Swift stream was disconnected after its first generated token: the worker logged `finish=abort`
and its active lease count returned to zero; cancellation was observed in 45 ms. This is live
native decode cancellation evidence. VRAM-wait/queued cancellation is covered by the fake-card
end-to-end tests, not a newly forced live GPU memory-contention experiment. No image sampling
or quality tests were added to this deployment run.

[Release checks](evidence/2026-11-16/request-cancellation/release-tests.log),
[wait cancellation](evidence/2026-11-16/request-cancellation/focused.log),
[shared demand](evidence/2026-11-16/request-cancellation/shared.log),
[live cancellation](evidence/2026-11-16/request-cancellation/live-cancel.json),
[deployment](evidence/2026-11-16/request-cancellation/deployment.json).
