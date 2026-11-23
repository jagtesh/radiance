#!/usr/bin/env python3
"""Merge a PEFT LoRA on Inkling 2 Mini's attention into a copy of the checkpoint, in place.

W' = bf16(W + (alpha / r) * B @ A) for the adapter's q, k, v, o and attention-gate matrices of
every layer; the adapter's Transformers module names map to the checkpoint's tensors as
  q_proj.linear -> attn.wq_du    k_proj.linear -> attn.wk_dv    v_proj.linear -> attn.wv_dv
  o_proj.linear -> attn.wo_ud    o_proj.gate_proj -> attn.gate_attn
(checked against the published merged model: the right pairing correlates 0.975 with its
difference from the original, the wrong one 0.000).

  merge_peft_lora.py ADAPTER_DIR CHECKPOINT_COPY.safetensors
"""
import json, re, struct, sys
import numpy as np
adir, path = sys.argv[1], sys.argv[2]
cfg = json.load(open(adir + '/adapter_config.json'))
scale = cfg['lora_alpha'] / cfg['r']
la = open(adir + '/adapter_model.safetensors', 'rb'); k, = struct.unpack('<Q', la.read(8)); dl = json.loads(la.read(k))
f = open(path, 'r+b'); m, = struct.unpack('<Q', f.read(8)); d = json.loads(f.read(m))
NAMES = {'q_proj.linear': 'wq_du', 'k_proj.linear': 'wk_dv', 'v_proj.linear': 'wv_dv',
         'o_proj.linear': 'wo_ud', 'o_proj.gate_proj': 'gate_attn'}
def lora(key):
    t = dl[key]; la.seek(8 + k + t['data_offsets'][0])
    return np.frombuffer(la.read(t['data_offsets'][1] - t['data_offsets'][0]), '<f4').reshape(t['shape']).astype(np.float64)
done, rel = 0, []
for key in sorted(dl):
    g = re.match(r'base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\.(.+)\.lora_A\.weight$', key)
    if not g:
        continue
    name = f'model.llm.layers.{g.group(1)}.attn.{NAMES[g.group(2)]}.weight'
    t = d[name]; a, b = t['data_offsets']
    delta = scale * (lora(key.replace('lora_A', 'lora_B')) @ lora(key))
    assert t['dtype'] == 'BF16' and list(delta.shape) == t['shape'], name
    f.seek(8 + m + a)
    w = (np.frombuffer(f.read(b - a), '<u2').astype(np.uint32) << 16).view(np.float32).reshape(t['shape']).astype(np.float64)
    out = (w + delta).astype(np.float32).view(np.uint32)
    f.seek(8 + m + a); f.write(((out + 0x7fff + ((out >> 16) & 1)) >> 16).astype('<u2').tobytes())
    rel.append(np.linalg.norm(delta) / np.linalg.norm(w)); done += 1
f.close()
print(f'{done} matrices merged at scale {scale:g}; relative change mean {np.mean(rel):.4f}, max {np.max(rel):.4f}')
