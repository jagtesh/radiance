# Retained development evidence

Completed scratch builds, temporary scripts and stale worktrees were removed on
2026-11-16 at the user's request. This directory preserves the bounded text
receipts needed by TASKS.md and the audit records. Receipt paths mirror their
original runtime/scratch paths; old paths in historical prose describe the original
measurement environment. Build trees and generated binary intermediates are not
retained. Older raw receipts and verbose build logs are compressed in
`historical-receipts.tar.gz`, retaining their scratch-relative paths. Current logs
are directly readable. Direct text logs have line-end whitespace normalized; the
manifest records their earlier hashes as well as retained hashes. Active API-key values were redacted from copied receipts; the manifest
marks redacted files and hashes the retained bytes.

Important current records:

- `memory-refusal/workspace-final.log`: 124 passing Rust tests.
- `memory-refusal/repeat-00.log` through `repeat-09.log`: 60 passing interleavings.
- `memory-refusal/final-live.log` and `final-live/overlap-*-journal.log`: final live checks.
- `memory-refusal/without-startup-handoff.log` and
  `without-idle-admission-parking.log`: **intentional failures with fixes removed**.
- `promotion-389ce67b/`: rebuilt/pushed/restarted main and passing live inference.
- `krea-v2/`: the V2 deployment's receipt logs (not a V1.2/V2 quality benchmark).
- `intervention-logs/`: turn-snapshot and shutdown qualification.
- `receipt-manifest.json`: retained receipt hashes and redaction markers.

`memory-refusal/reproduce.py` retains the real overlap check and one synthetic
portrait fixture. It stops Swift and performs GPU inference: run intentionally
from the repository root under the deploy and GPU-experiment locks. It writes
new receipts to a fresh /tmp/radiance-memory-overlap-* directory. It uses the
current configured API-key file without printing the key. No check runs merely
by opening these documents.

The completed Sol Krea-quality investigation is retained under `krea-quality/`;
its scratch directory was removed. Read ../../2026-11-16-krea-quality.md.
Astra's audit did not complete; see ../../2026-11-16-astra-memory-audit-interim.md.
