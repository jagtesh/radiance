# Correct native target inference on AMD

The byte-identical MegaCapybara v1.38 Linux executable completed real target
inference on R9700 through ZLUDA v7 and an explicit compatibility layer.
This is a target-only, single-conversation correctness milestone. DFlash2,
forest verification, long-context fixtures, broad quality and sustained or
concurrent performance are separate gates.

The genuine complete Tiny model loaded790 blobs with checksums OK. The
server completed all four native warmups, then returned exactly `HELLO`
with a normal stop. A second ordinary HTTP request asked it to compute
17+25 and return JSON; it returned `{"answer":42}` with a normal stop.
Both requests used temperature0, seed42 and thinking disabled. The first
used22 prompt/3 completion tokens; the second39/12. Raw requests, responses,
memory/progress observations and source/hash receipts are retained in
[the target milestone](../results/20261031-unchanged-engine-native-target-v17/target-milestone.json).

The model is the publisher's genuine `qwen3.8-27b-tiny.mcapy`,
16594763776 bytes, SHA256
`5bec1521fd7f1c99a5150ae37dca06122fbf5745f1b7baa167cf20cfd7c41118`.
The executable retained SHA256
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`
before and after execution. Neither an installed bundle nor production
service was changed. Model files remain intact.

The unchanged executable does **not** imply an unchanged runtime. The
experiment explicitly uses a diagnostic RTX5090 identity override,
hash-selected transformed PTX, a native short-prefill ABI adapter, and an
attention resource adapter. The GPU's actual hardware is R9700.

- Small GEMV MX instructions use the independently tested scalar lowering,
  with native matrix layouts and optional cache hints handled explicitly.
- Committing short-prefill chunk bodies use the original unclustered fused
  recurrence, one token at a time, through a checked native ABI adapter.
- The attention module lowers missing x2-trans shared loads across affected
  entries. Only the selected BF16-KV attention00 kernel has its shared-memory
  layout compacted67584→65536 bytes, with matching host resource requests.
- The previously validated full019 TF32 lowering remains available.

The [DeltaNet report](native-deltanet-dispatch.md) distinguishes independent
numerical cases, exact adapter comparisons, and the two rejected native
attempts. Initial synthetic adapter fixtures reversed native integer
arguments12/13; they were marked superseded. The corrected fixture checks
the original PTX count argument independently, and the live run records
actual rows16/offset0/zero cache pointers before successful execution.

All24 audited kernel lookups succeeded and no audited kernel launch failed.
The official trace still contains six real runtime/API errors: startup
context/procedure/export-table queries and one CUkernel shared-attribute
request returning `INVALID_VALUE`. The attribute failure did not prevent
correct attention launches or these responses. Its narrowly selected
canonical-CUfunction compatibility repair is a separate follow-up; errors
were not silently converted into success.

Startup took848.16 seconds; the full diagnostic took896.63 seconds. These
elapsed values include synchronous tensor inspection, official API tracing,
software instruction lowering and four native warmups. `throughput_valid`
is false. They do not establish a representative throughput comparison or
an engineering ceiling. Host available memory stayed above9.59GiB; all
processes exited and the shared GPU experiment lock was released.
