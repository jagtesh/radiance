# Part 1: sources

- Numbers: `experiments/qwen35-quant/RESULTS.md` (method, every table), `results/*.json`.
- Architecture claims: `docs/UPSTREAM_PLUGIN_FEASIBILITY.md`, `docs/MINIMAL_FORK_EFFORT.md`.
- Known to be superseded by part 2's framing: the "What keeping everything would cost" section
  compares the wrong pair of options (it includes radium's multi-process design forced onto
  upstream, which nobody wants), and its text says upstream keeps no RAM copies; upstream keeps RAM
  copies of everything a park copies except the weights, which it re-reads from the container.
