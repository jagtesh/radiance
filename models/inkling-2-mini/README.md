# Inkling 2 Mini

Radiance serves this model as `radiance-inkling-2-mini`. Its native container
combines the looped decoder, image encoder, tokenizer, chat template and the DFlash2 drafter.
The R9700 profile verifies up to fifteen tokens copied by prompt lookup. When lookup misses,
the neural head proposes seven tokens using its trained eight-row block. The
conversion uses the published NVFP4 and MXFP8 expert tensors and searches
adaptive M2XFP4 scales for each routed expert and the main attention projections.
It stores the output table as 8-bit E4M3 codes and keeps the image tower, input
embedding, and cross-pass controllers at their source precision.

The release ships the experts of layers 20 to 23 at 8 bits (MXFP8) and the other twenty layers'
at 4 (NVFP4). The 4-bit ones are re-encoded as M2XFP4; the 8-bit ones stay 8-bit, as block fp8 at a
fixed power-of-two scale, which holds the release's values to 1e-6 where M2XFP4 lost 8.0% (relative
Frobenius norm) at the same step time (2026-11-30).

The drafter is incoai's DFlash2 (`incoai/Inkling-2-Mini-DFlash2`), served as a seven-node tree
with a path-probability floor of 0.3: 147.5 tok/s at temperature 1 and 239.6 greedy on one R9700,
against 126.2 and 192.9 for the release's own DSpark drafter it replaced on 2026-11-30
([measurements](../../experiments/inkling-dflash2/README.md)). The containers no longer carry
DSpark.

To reproduce the archives from the repository root, use the published checkpoint at revision
`ed40e7da625f594fc9c4990f5f66be24873c22d7`.

```sh
hf download thinkingmachines/Inkling-2-Mini \
    --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
    --local-dir models/inkling-2-mini/source
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir models/inkling-2-mini/dflash2
build/bin/rad-convert --gpus 0 --home build/radiance_home --kernels libr4d \
    --recipe data/recipes/inkling-2-mini-x8-df2.recipe \
    --chat-template deploy/chat-templates/inkling-2-mini.jinja \
    --draft-model models/inkling-2-mini/dflash2 --max-spec 7 --max-seqs 1 \
    --kv-cache-dtype bf16 --max-ctx 16384 \
    models/inkling-2-mini/source -o models/inkling-2-mini/inkling-2-mini-x8-df2.rad
```

Add `--reuse models/inkling-2-mini/inkling-2-mini-x8-df2.rad` to copy the trunk from the
existing archive (15 s) where only the drafter or its recipe changed. The no-filter archive
(`inkling-2-mini-unbound-v2-x8-df2.rad`) is the same conversion over a trunk with nokeepai's
Unbound v2 LoRA merged into the 120 attention matrices (`lora/unbound-v2-r64`,
`experiments/inkling-kernels/merge_peft_lora.py` on a copy of the checkpoint); it was made by
reusing the earlier merged archive's trunk.

The served configuration uses one AMD GPU, BF16 KV, and a 262,144-token context limit (the card's bound: 44 KiB of KV a token; the model card allows 1M). Each of the 48 decoder
visits owns its attention and convolution state. The three passes through the
middle 12 layers share their weights.

The gfx1201 manager route was tested with text, streamed reasoning, red and blue
image inputs, automatic and required tool calls, and a tool result fed back to
the model. A 1,711-token recall request returned the same answer on replay and
reused 1,680 prompt tokens. [Archive checksum and source metadata](archive.json)

Kernel and serving measurements for this model are in the [R9700 benchmark](../../experiments/inkling-kernels/README.md).
