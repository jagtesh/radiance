# Branch cleanup — 2026-11-10

The correct integration branch is **main**. The fetched Codeberg remote advertises
`refs/heads/main` as HEAD and has only that branch. Our completed engine,
deployment, media, audit and handoff changes are already committed on local main.
`git merge --ff-only origin/main` reports **Already up to date**. Before this audit
commit, main was 125 commits ahead and 0 behind the remote, at `dca1a7ff145e824706867f074a47d9d8e18e8f5a`;
the remote tip was `451b136874084650992668bed9e8662deb58de88`. No source merge or switch to an old
update branch is needed. This cleanup does not publish local commits to Codeberg.

## Deletion decision

**Deleted 0 branches.** None of the six other local branch tips is an ancestor of
main, and every branch also has patches without an exact equivalent in main.
No forced deletion or synthetic merge was used to classify these histories as
integrated. Existing worktrees were retained and were clean at inspection.

| Unmerged local branch retained | Commits absent by ancestry | Exact patch equivalents | Patches without exact equivalent | Checked-out worktree |
|---|---:|---:|---:|---|
| `backup/ngram-first-pre-rebase-20261109` | 96 | 68 | 28 | — |
| `backup/pre-local-rebase-20261025` | 36 | 29 | 7 | — |
| `backup/pre-radiance-update-20261025` | 32 | 26 | 6 | — |
| `update/glimmer-native` | 9 | 1 | 8 | `/opt/radiance/build/glimmer-source` |
| `update/local-rebased` | 43 | 35 | 8 | `/opt/radiance/build/local-rebase` |
| `update/radiance-1.12-m2xfp` | 4 | 1 | 3 | `/opt/radiance/build/upstream-update` |

Counts are against the pre-audit main tip. A non-equivalent patch does **not** by
itself establish that its feature is missing: several features were replayed
with conflict adaptations, split/squashed, or deliberately superseded by newer
upstream implementations. For example, main contains Glimmer graph/rotary work
under newer commits; the old branch still has distinct commit/patch history.
`docs/RADIANCE-REBASE.md` records the decisions and retains unpromoted research
only in backups. Do not restore old scheduler, RPATH or sampler experiments just
to eliminate a historical branch.

## Other relationships and references

- `backup/pre-radiance-update-20261025` is contained in
  `backup/pre-local-rebase-20261025`.
- `update/local-rebased` is contained in
  `backup/ngram-first-pre-rebase-20261109`.
- `update/radiance-1.12-m2xfp` is contained in `update/glimmer-native`.
- These relationships are between retained historical branches, **not main**,
  so they do not qualify for merged-to-main deletion.
- `refs/remotes/model-source/m2xfp` is a retained tracking ref with no configured
  `model-source` remote. Its tip `f59dfa8b` has 8 commits absent by ancestry from
  main and was preserved rather than pruned as merged.
- `origin/main` is fully included in local main. `origin/HEAD` is a symbolic
  pointer, not another feature branch. Neither is deleted.
- `build/tool-strict-source` is a clean detached worktree at `bee54701`, with no
  local branch to delete. No working directory or build artifact was removed.
- No service, model residency or KV state was changed.

[Machine-readable inventory](../results/branch-cleanup-20261110/inventory.json)
records every branch tip, non-equivalent commit and subject, exact patch matches,
worktree paths, and tracking refs. Recheck ancestry after any future merge;
a branch's name or age is not sufficient evidence that it is disposable.
