# Inkling 2 Mini

Radiance serves this model as `radiance-inkling-2-mini`. Its native container
combines the looped decoder, image encoder, tokenizer, chat template and BF16 DSpark head.
The R9700 profile verifies up to fifteen tokens copied by prompt lookup. When lookup misses,
the neural head proposes seven tokens using its trained eight-row block. The
conversion uses the published NVFP4 and MXFP8 expert tensors and searches
adaptive M2XFP4 scales for each routed expert and the main attention projections.
It stores the output table as 8-bit E4M3 codes and keeps the image tower, input
embedding, and cross-pass controllers at their source precision.

To reproduce the archive from the repository root, use the published checkpoint
at revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`.

```sh
hf download thinkingmachines/Inkling-2-Mini \
    --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
    --local-dir models/inkling-2-mini/source
build/bin/rad-convert --gpus 0 --home build/radiance_home --kernels libr4d \
    --recipe data/recipes/inkling-2-mini-m2xfp4.recipe \
    --chat-template deploy/chat-templates/inkling-2-mini.jinja \
    --max-spec 0 --kv-cache-dtype bf16 --max-ctx 16384 \
    models/inkling-2-mini/source -o models/inkling-2-mini/inkling-2-mini-target.rad
python3 tools/inkling_dspark_weights.py \
    models/inkling-2-mini/inkling-2-mini-target.rad \
    models/inkling-2-mini/source/mtp.safetensors \
    models/inkling-2-mini/inkling-2-mini-m2xfp4-head8.rad \
    --unembed models/inkling-2-mini/source/model-00001-of-00001.safetensors --consume-target
```

The served configuration uses one AMD GPU, BF16 KV, and a 262,144-token context limit (the card's bound: 44 KiB of KV a token; the model card allows 1M). Each of the 48 decoder
visits owns its attention and convolution state. The three passes through the
middle 12 layers share their weights.

The gfx1201 manager route was tested with text, streamed reasoning, red and blue
image inputs, automatic and required tool calls, and a tool result fed back to
the model. A 1,711-token recall request returned the same answer on replay and
reused 1,680 prompt tokens. [Archive checksum and source metadata](archive.json)

Kernel and serving measurements for this model are in the [R9700 benchmark](../../experiments/inkling-kernels/README.md).
