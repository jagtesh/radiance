# Planning graphs

Decision graphs: the facts established, the decisions open, the options under each decision and
what each option implies, as one JSON document a project, shown by one viewer.

- `viewer/index.html`: the viewer and editor (no dependencies). Focus shows one question at a
  time with the facts that bear on it and its options; Map shows the whole graph as an outline.
  Options take yes / not now / no (or yes with changes), decisions can be deferred, every node
  takes a note, and the page keeps snapshots and exports and imports the JSON.
- `build.py GRAPH.json OUT.html`: embeds a graph into the viewer as one self-contained page that
  opens from disk or publishes as an artifact.
- `radium-roadmap/graph.json`: the radium roadmap (2026-11-29). `radium-roadmap/index.html` is
  built; published at https://claude.ai/artifact/4BTEP51ZBKAJPwnnnmvaDm
  (slug `19c104d8-153b-4eb2-82bd-18dc9c827a70`).

## The format (`decision-graph`, version 1)

```json
{ "format": "decision-graph", "version": 1,
  "meta":  { "id": "radium-roadmap", "title": "...", "description": "...", "created": "2026-11-29", "revision": 1 },
  "maps":  [ { "id": "kernels", "title": "...", "description": "..." } ],
  "nodes": [ { "id": "k-d-order", "kind": "decision", "title": "...", "body": "...",
               "map": "kernels", "parents": ["..."], "choose": "one",
               "evidence": ["docs/..."], "recommended": true } ],
  "review":    { "k-o-fix": { "state": "accepted", "note": "...", "change": "...", "auto": true, "via": "id", "at": 0 } },
  "snapshots": [ { "name": "radium-roadmap-snap-20261129-170612", "label": "...", "description": "...", "at": 0, "review": {} } ] }
```

- `kind`: `fact`, `decision`, `option`, `implication`, `risk`, `question`, `task`, `group`.
- A node sits under each of its `parents` (the graph is a DAG); with no parents it is a root of
  its `map`.
- A decision's `choose` is `one` (pick one option) or `any` (accept or reject each option, then
  order the accepted ones: `review[decision].order` lists option ids, first is done first). Its
  options are its `option` children; an option may hold further decisions.
- `review` holds the reader's answers. Every node can carry a `note`. Only options carry a
  `state`: `accepted`, `rejected`, `deferred` (not now; the note says until when) or `modified`
  (accepted with the text in `change`); a decision can be `deferred` as a whole or `rejected`,
  meaning set aside. Entries with `auto` are derived, never chosen:
  accepting an option accepts every option leading to it, and under a `choose: one` decision
  marks the other options rejected; `via` names the option that caused it.
- A decision may carry `lead` (one or two plain sentences shown under the question; `body` then
  sits behind "More background") and `context` (ids of the facts to show with it).
- A node whose every path passes an option not chosen (or a decision set aside) is not
  applicable: its decisions are not counted as open.
- Snapshot names are `<meta.id>-snap-YYYYMMDD-HHMMSS`; label and description are optional.
- `graph.json` carries no `review`; an exported copy carries the review and the snapshots.

## Where the answers live

Published, the page keeps the review in the artifact's database: document `review/<meta.id>`
(`{graphId, revision, updatedAt, review}`) and one document a snapshot in `snapshots/`. Claude
reads them with the artifact tools (`db_get`, `db_list`). Opened from disk, it keeps them in the
browser's local storage; use "Save as" to hand a copy over.
