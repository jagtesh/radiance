# Radiance upstream rebase

The follow-up request is to merge our native changes carefully over upstream,
retaining changes that still make sense. Work happens in an isolated worktree;
no router/backend restart or GPU inference is part of this operation.

## Progress

- [x] Preserve the pre-update history at `backup/pre-radiance-update-20261025`.
- [x] Integrate upstream 1.12 plus model-required M2XFP4 support separately.
- [ ] Finish the unmodified upstream + M2 host-test baseline.
- [ ] Replay the local history in an isolated worktree.
- [ ] Audit each native optimization against the new upstream implementation.
- [ ] Resolve overlapping changes, preserving upstream correctness and APIs.
- [ ] Rebuild and run host regressions and meaningful local regression checks.
- [ ] Update reproducible build pins and next-load profile, retain old rollback.
- [ ] Move the application branch to the validated rebased history and commit receipts.

## Audit requirements

Review cache snapshots/recurrent checkpoint ownership, asynchronous proposal
transport and cancellation, sampler eligibility/fallbacks, gated MXFP4 fusion,
experimental kernel registrations, build-time tracing gates, and MiB rounding.
Preserve experiment sources/results as historical evidence; old GPU performance
and parity measurements do not validate the new upstream engine. Record whether
each feature is retained, adapted, superseded upstream, or deferred, and why.

The earlier trial rebase was aborted at 31 native-file conflicts. The current
attempt will resolve those conflicts deliberately rather than adopting either
side wholesale. Keep the running 1.3 binary/plugin bundle intact throughout.
