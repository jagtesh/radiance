# AMD's Qwen3.8-27B benchmark inputs

This directory records AMD's GSM8K accuracy evaluation, not Radiance's eight-prompt
throughput suite. The AMD card is pinned to revision
`5233554c5fa56afda40150556b95573c2d7d29c0`.

- `amd-model-card.md`: AMD's published report and commands.
- `published-settings.json`: explicit sampling, task, client, and server settings.
- `amd-thinking-command.sh`, `amd-nonthinking-command.sh`: verbatim published
  commands, for reference. They require lm-eval and AMD's original endpoint; they
  are not silently adapted to the local server.
- `gsm8k_nothink.yaml`: AMD's exact custom task. Each question is followed by an
  answer prefix with an already closed empty thinking block.
- `train.jsonl`, `test.jsonl`: the original OpenAI GSM8K data, pinned by Git commit
  and SHA256. 7,473 training examples and 1,319 test questions, with answers.
- `gsm8k-current-upstream.yaml`: a pinned current harness task, explicitly not
  claimed to be the undisclosed version AMD used.
- `manifest.json`: source versions and hashes of recovered material.

## Limits on exact reproduction

AMD states five-shot evaluation, but does not publish the harness version,
few-shot/random seeds, selected exemplars, or logged rendered prompts. Therefore
we have the question corpus and the published custom formatting, not the exact
complete five-shot request bytes from AMD's original run. Do not substitute the
first five training examples and describe that as their original prompt.

The standard task is raw `Question: ...\nAnswer:` completion, not ordinary chat.
Nonthinking is approximated with AMD's preclosed `<think>` block; its YAML's
sampling defaults are explicitly overridden by AMD's published CLI arguments.
Top-p and other sampling values are in `published-settings.json`.

AMD's commands use vLLM, TP1, a 16384-token model limit, client concurrency 16,
and no specified speculative decoding. They report accuracy, not tokens/second.
The downloaded Radiance bundle has AMD's trunk but uses E4M3 activations and a
converted FP8 output head; AMD describes dynamic MXFP4 activations. DFlash2 is an
additional serving choice. Accordingly the live Radiance route cannot be called
an exact reproduction of AMD's runtime, even with identical input requests.

The local production route preserves medium reasoning, headroom, and critic
reservation for interactive testing; it has not been silently reconfigured to
match the benchmark. No full GSM8K evaluation has been run here.
