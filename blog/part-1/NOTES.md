# Part 1: sources

- Numbers: `experiments/qwen35-quant/RESULTS.md` (method, every table), `results/*.json`.
- Architecture claims: `docs/UPSTREAM_PLUGIN_FEASIBILITY.md`, `docs/MINIMAL_FORK_EFFORT.md`.
- Known to be superseded by part 2's framing: the "What keeping everything would cost" section
  compares the wrong pair of options (it includes radium's multi-process design forced onto
  upstream, which nobody wants), and its text says upstream keeps no RAM copies; upstream keeps RAM
  copies of everything a park copies except the weights, which it re-reads from the container.
- **Corrected by measurement on 2026-11-29** (part 2): the page lists "fast model swaps from RAM
  copies of weights" as radium-only and calls swap latency the first open question. Upstream keeps
  RAM copies too (a background host fill after a park) and restores at the same rate. The page
  carries a dated correction.
