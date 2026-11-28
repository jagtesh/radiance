# Live worker handoff

Pause text requests at a committed token boundary, free the old worker's allocations, update
the worker, and resume those requests over the same client connection. Start with opt-in,
single-choice streaming Chat Completions and keep the current drain path as the default.
This plan assumes the same manager process and a compatible manager/engine protocol throughout
the operation. A manager restart or protocol bump needs a separate reconnect and resume design.

## Operator flow

1. Prepare a handoff for a model. The manager holds new requests, checks every active request
   for eligibility, and returns an operation ID. The worker freezes scheduling after its
   issued steps and speculative bookkeeping settle. The manager keeps client connections open
   with SSE comments while it receives the checkpoints.
2. Validate all checkpoints and store them within a manager-owned RAM budget, with a private
   disk fallback. Confirm each durable checkpoint matches the manager's stream cursor before
   allowing the old worker to exit. An operator can abort while that worker is still paused.
3. Run the full Radiance build and resume the handoff. The manager verifies the replacement's
   identities, supplies its checkpoints, and opens the admission gate when each restored
   request has one owner. A single restart action can drive the same process when the replacement
   has already been built. Status reports progress, checkpoint sizes, and failure reasons.

The manager needs separate prepare, status, resume, and abort actions because the full build may
run between prepare and resume. Configure the pause, checkpoint, and restore budgets, SSE comment
interval, and storage limits in `radiance.conf` with corresponding entries in
`radiance.defaults.conf`. Clients and upstream proxies still control their own deadlines.

## Checkpoints and streams

- The first milestone stores the effective request, original arrival and priority, prompt and
  committed output tokens, remaining token budget, sampling and grammar state, and the stream's
  progress. Rebuild model state from those tokens without resampling them or emitting them again.
  Initially refuse handoff for any request state the checkpoint cannot represent.
- The manager owns a logical request lease and a reconnectable worker transport. Move ownership
  once per handoff using a worker generation and sequence numbers for complete SSE events.
  Preserve the response ID, tool-call IDs, parser and detokenizer state, and the last event sent
  on the still-open client socket. Finish, usage, and `[DONE]` must each be emitted once. If the
  client disconnects during the pause, cancel that logical request and release its checkpoint.
- The second milestone saves compatible attention KV, recurrent and convolution state, and
  sliding-window state. Match tokenizer, template, model, sampling semantics, layouts, and
  stable adapter artifact identity before restoring. On a KV-layout mismatch, replay the
  committed tokens if the replacement still matches the generation semantics. Rebind LoRA
  slots by adapter identity. Swift Pi's process-local adapter IDs cannot identify a checkpoint
  across workers.
- Store a versioned manifest with checksums and atomic publication. Charge storage to manager
  limits before committing the manifest. Keep checkpoint files private, retain them only for
  the handoff, and keep prompts and tool output out of operational logs.

The current HTTP body owns a single worker socket and lease. Scheduler preemption retains the
sampler and output sink inside that worker. Those paths need a transport and request checkpoint
boundary. Idle KV persistence can inform the storage format, but it does not contain active
request state and currently skips a worker that loaded a LoRA.

## Failure and verification

Before the old worker exits, a timeout or incompatible checkpoint should unpause it and reopen
admission. After exit, keep the checkpoint for bounded retries with a compatible replacement.
If none can restore it, return an explicit terminal stream error. Recovery must use the normal
Radiance build and worker binary.

Start with fake-worker tests for exactly-once SSE delivery, disconnect, backpressure, readiness,
rollback, and restore retry. Test scheduler barriers during prefill, decode, and speculative
verification. Inject disk full, corruption, and incompatible identities. Qualify on Swift Pi
with two active streams, a pause partway through tool arguments, RAM and disk checkpoints, and
a fixed-seed comparison of output and usage. Verify the worker PID changes while the client
connection survives. Land implementation separately from the KV parking deadline fix.
