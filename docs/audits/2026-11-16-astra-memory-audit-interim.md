# Memory-management audit: interim leads

Status: **incomplete**. The requested `gpt-6-astra` subagent supplied early findings,
but its final turn failed a hardware-key authentication requirement. No completed
Astra report or reproduction results were delivered. The parent independently
checked the source paths below. These are unresolved leads, not promoted fixes.

## High-priority follow-ups

1. **Queued claims are not bound to their original process generation.**
   `manager/src/manager.rs:863` spawns arbitration with a reusable Worker Arc and
   a cloned original control socket. `arbiter.rs:298` takes the arbitration lock
   before `arbiter.rs:353` captures the claimant PID. If a queued worker dies and
   restarts before that first lock acquisition, the old claim can capture the new
   PID; its reply still goes to the old control socket. Source-level lifecycle
   gap confirmed; stop/restart-before-first-lock reproduction remains pending.
   Capture original PID/generation and an absolute deadline at CLAIM receipt,
   then revalidate before orders and grant.

2. **The claim deadline begins after the initial arbitration-lock wait.**
   `arbiter.rs:320` starts its timer inside arbitrate_locked. The engine-side
   timeout can expire while a claim is queued, leaving later arbitration for an
   expired caller. Source ordering confirmed; a bounded late-grant test is pending.

3. **Fake pre-admission semantics differ from the real image path.**
   `core/server/images.cpp:1013` admits the HTTP image request before
   `gen_lora_acquire` at line 1021. `core/engine_mem.cpp:219` reports the server's
   admitted count. The fake regression waits for its memory claim before raising
   its inference count. Its idle-report branch does not establish that two real
   image requests waiting on LoRA allocations can make progress. The live
   Swift-startup/Krea tests verify the global handoff path; they do not prove this
   broader idle-claim exception matches image-engine behavior. Source mismatch
   confirmed; two-image-claim reproduction and executor-safe fix remain pending.

4. **Exit protection can become stale before an exit order is sent.**
   The safety gate validates a snapshot; `arbiter.rs:602` later issues exit orders
   without atomically reserving manager admission or rechecking that snapshot.
   The engine rejects its own admitted work, but an HTTP request accepted by the
   manager and not delivered to the engine is a distinct race window. Candidate
   TOCTOU hole; runtime reproduction pending.

## Accounting hypothesis, not a demonstrated overgrant

`arbiter.rs:704` ages outstanding reservations out after 10 seconds when DONE,
or 60 seconds otherwise, and infers commitment from device-wide free-memory
changes. Astra was investigating attribution and expiry counterexamples when its
turn failed. A concrete overgrant sequence was not delivered. Do not report this
as a proven production failure; it needs an independent reservation-ledger test.

## Existing evidence and limits

The fix in `389ce67b` passed 124 Rust tests, four relevant production C++ tests,
60 repeated synthetic interleavings, and three final real Swift/Krea overlaps
with exact Swift identity. Those results do not close the leads above.
Retained receipts: `evidence/2026-11-16/memory-refusal/`.
