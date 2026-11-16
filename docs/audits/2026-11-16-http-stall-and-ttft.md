# Unread client requests and TTFT investigation

The user reported worse between-turn TTFT after the cache change, then an apparently hung active
request. At inspection the manager and both workers were ready, with zero active/held requests,
zero arbitrating claims and no pending restart. Swift's latest logged request had finished at
22:12:43 UTC. This did not establish a worker-side request drop.

Socket inspection found two established client connections with unread data: about 9.27 MB on
one socket and 1413 bytes on another, unchanged over several observations. A non-consuming
`MSG_PEEK` through a duplicated process descriptor identified the queued request lines as
`POST /v1/chat/completions HTTP/1.1` and `POST /mcp HTTP/1.1`. The chat Content-Length was
17,623,071 bytes. Only request lines and byte counts were retained; no authentication headers
or payloads were recorded. The queued chat request had not reached the inference worker.

A source-level lifetime bug was confirmed: `watch_hangup` spawned a detached task holding a
socket duplicate. If the HTTP connection future was dropped, cancelled, or errored without a
normal shutdown, the watcher could keep TCP alive after its HTTP reader disappeared. Existing
handler errors were discarded, preventing attribution of the initial handler exit in this live
incident. This defect matches the observed orphaned unread connection; its exact initial trigger
is not proven from the old logs.

The watcher now has an abort-on-drop owner scoped to the HTTP connection task, including error,
cancellation and unwind paths. The fake worker uses the same ownership. Connection errors are
logged with the client address. A focused loopback regression cancels a connection handler and
requires the client to receive EOF within one second. It passes with cleanup; removing cleanup
makes it fail with the expected timeout. The complete Rust workspace passed. A whole production
build completed before manager restart and Swift startup. No sampling or test inference was run.

The restart closes the old orphaned sockets; their requests need a fresh client retry. The
startup/readiness receipt verifies the running manager and Swift executable hashes against the
latest build. It does not establish an end-to-end inference result for the user's retried request.

TTFT is a separate issue. Recent image/text alternation restored Swift weights in 284–1495 ms;
some restores included 1.52–3.99 GiB from transient disk fallback because the manager's RAM pool
could not grow. This is real additional latency. The 22:12:43 completion reported 6.01 s TTFT,
25,755 prompt tokens and 22,720 reused tokens; restoring 11.96 GiB of weights took 1495 ms. The
remaining time is not individually attributed by this log. Other requests re-prefilled thousands
of tokens, and the first request after restart also restored saved KV/snapshot data.

Pre-cache-change logs already include 4.41–6.22 s TTFT and one 41.25 s request that reused only
2048 of 96,289 prompt tokens. These are different requests, not a controlled before/after
comparison. They show that cache removal cannot be assigned as the sole cause from the current
logs; they do not disprove the user's regression. The 15 GiB LoRA cap, RAM-first parking and ban
on persistent base layouts remain in force. A matched-turn timing breakdown remains open.

Evidence: [queued request metadata](evidence/2026-11-16/http-stall/queued-requests.json),
[regression](evidence/2026-11-16/http-stall/regression.log),
[without cleanup](evidence/2026-11-16/http-stall/without-cleanup.log),
[workspace](evidence/2026-11-16/http-stall/workspace.log),
[recovery](evidence/2026-11-16/http-stall/recovery.json).
