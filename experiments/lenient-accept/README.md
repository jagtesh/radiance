# Lenient draft acceptance (experiment, 2026-11-12)

`--draft-coupling on` plus two engine flags, set in Swift's `[model:radiance-swift]` section of radiance.conf (llama-swap profiles at the time):

- `--draft-leniency L` (default 1; Swift's profiles set 64). A sampled request keeps a draft token x with
  probability min(1, L * P(x) / Q(x)), P being the request's own filtered law (temperature, top_k,
  top_p, penalties, grammar) and Q the walk's law. L = 1 is the exact maximal coupling, bit for bit.
  L > 1 is NOT exact sampling: it trades fidelity to P for accepted drafts. A token outside the
  request's candidate set (P(x) = 0) is never kept. Greedy (temperature 0) requests are untouched.
- `--draft-q-temp T` (default 0.6; Swift's profiles set 0.3): temperature of the walk's Q.

Measured on Swift 1.5 MXFP4 + DFlash2, DF16, one stream, private engine, R9700. Tokens/s is the
server's own decode timing; the step is 33.4-34.0 ms in every row (39 ms at 22k context).

| workload (sampled, T=1 unless said) | off | L=1 q0.6 | L=8 q0.3 | L=64 q0.3 |
|---|---|---|---|---|
| prose, 6 prompts | 74.7 | 76.5 | 117.3 | 127.5 |
| prose, request temperature 0.6 | - | - | 103.5 | 112.2 |
| prose, request temperature 0.3 | - | - | - | 91.1 |
| prose after a 22k-token context | 60.2 | - | - | 98.0 |
| code, 4 prompts | 207.3 | - | - | 275.5 |
| reasoning (medium) + JSON, 3 prompts | 151.1 | - | 204.3 | 226.6 |

Greedy prose is 80.7 tokens/s with or without the patch. Accepting every in-set draft (L = 1e6,
q 0.1) gives 128.6 on prose, so L = 64 is at the rule's ceiling.

Per-position acceptance on prose at L = 64: 0.92 0.84 0.73 0.70 0.66 0.62 0.64 (exact rule:
0.68 0.60 0.58 0.51 0.52). The decay with depth is the drafter's: it is the same at DF8.

Quality checks made: mean log-probability of emitted prose tokens -0.60 (exact) vs -0.77 (L = 64)
at T = 1, -0.45 at T = 0.6; the reasoning answers were correct in every setting; the generated
Python ran and passed its own tests. Four streams at once (prose): 169 tokens/s aggregate off, 295 at L = 64. Not checked: long agentic sessions, tool calls.

Tried and dropped: a second drafter pass with the first k drafts unmasked (acceptance at the first
refined position fell 8-18 points; the drafter never saw a real token past the anchor in training).

`lenient_run.sh` runs configs on a private engine (port 18600) and restores production Swift;
`prosebench.py` is the workload (SET=prose|code|reason|long).
