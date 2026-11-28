"""gguf_to_fork.py SRC.gguf DST.gguf -- a llama.cpp Qwen3.5 GGUF in the fork's conventions, exactly.

The fork reads Qwen3.5 under Hugging Face's tensor names and layout (qwen35_fp8 / qwen35_w8a8),
and its metadata already under either GGUF or HF keys. llama.cpp's Qwen3.5 converter
(conversion/qwen.py, Qwen3NextModel and _LinearAttentionVReorderBase) changed the tensors; this
undoes what can be undone without touching a quantised value:

  - value heads: llama.cpp reorders the delta net's value heads from grouped-by-key-head to tiled
    (grouped h = g*vpk + v  ->  tiled t = v*nk + g). Rows of in_proj_qkv's V part, in_proj_z,
    in_proj_a/b, A_log, dt_bias and conv1d's V channels are moved back (whole rows: exact for block
    data). out_proj's input COLUMNS were reordered too, in 128-wide head blocks inside 256-wide
    quantisation blocks, so they cannot be moved back: out_proj stays tiled and the fork's GEMM reads
    its activation through the permutation (gemm_nt_gguf's a_heads_* parameters);
  - ssm_a holds -exp(A_log): A_log = log(-a), rounded to bf16, recovers the checkpoint's bf16 value;
  - attn_gate at Q4_K beside attn_qkv at Q5_K: Q4_K blocks are rewritten as Q5_K (the fifth bit 0;
    the same values), so the two join into the fork's fused ssm_inz;
  - names: llama.cpp's -> Hugging Face's; the M-RoPE section key added under its HF name.

Not undone, and not needed: llama.cpp adds 1 to the zero-centred norm gains (in bf16), so the fork
serves this file's gains as they are (no `1 +`).

--check dequantises every written tensor and compares it with the source's under the inverse map.
"""
import argparse, sys
import numpy as np
sys.path.insert(0, "/opt/llama.cpp/gguf-py")
from gguf import GGUFReader, GGUFWriter, GGUFValueType, GGMLQuantizationType as Q
from gguf.quants import dequantize


def kv_value(f):
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        sub = f.types[-1]
        if sub == GGUFValueType.STRING:
            return [bytes(f.parts[i]).decode("utf-8") for i in f.data], t, sub
        return [f.parts[i].tolist()[0] for i in f.data], t, sub
    if t == GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode("utf-8"), t, None
    return f.parts[f.data[0]].tolist()[0], t, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    r = GGUFReader(a.src)
    meta = {f.name: f for f in r.fields.values()}
    arch = kv_value(meta["general.architecture"])[0]
    assert arch == "qwen35", arch
    gi = lambda k: int(kv_value(meta[f"qwen35.{k}"])[0])
    nk, nv = gi("ssm.group_count"), gi("ssm.time_step_rank")
    hk, inner = gi("ssm.state_size"), gi("ssm.inner_size")
    hv = inner // nv
    vpk = nv // nk
    nlayer = gi("block_count")
    # grouped position h reads tiled position t(h)
    tiled_of = np.array([(h % vpk) * nk + h // vpk for h in range(nv)])

    def heads_rows(n_head, rows_per_head):
        return (tiled_of[:, None] * rows_per_head + np.arange(rows_per_head)[None, :]).reshape(-1)

    tensors = {t.name: t for t in r.tensors}
    w = GGUFWriter(a.dst, arch)
    skip = {"general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    for name, f in meta.items():
        if name in skip or name.startswith("GGUF."):
            continue
        val, t, sub = kv_value(f)
        w.add_key_value(name, val, t, sub)
    sec = kv_value(meta["qwen35.rope.dimension_sections"])[0] if "qwen35.rope.dimension_sections" in meta else None
    if sec:
        w.add_key_value("rope_parameters.mrope_section", " ".join(str(x) for x in sec if x), GGUFValueType.STRING)
        w.add_key_value("rope_parameters.mrope_interleaved", 1, GGUFValueType.UINT32)
    w.add_key_value("radiance.gguf.vhead_order", "tiled_out_proj", GGUFValueType.STRING)

    out = []   # (hf name, numpy data, raw ggml shape (ne), type, src name, row map or None)

    def put(hf, src, rows=None, data=None, qtype=None):
        t = tensors[src]
        d = t.data if data is None else data
        if rows is not None:
            d = d[rows]
        out.append((hf, np.ascontiguousarray(d), [int(x) for x in t.shape], qtype or t.tensor_type, src, rows))

    pre = "model.language_model"
    put(f"{pre}.embed_tokens.weight", "token_embd.weight")
    put(f"{pre}.norm.weight", "output_norm.weight")
    if "output.weight" in tensors:
        put("lm_head.weight", "output.weight")
    for l in range(nlayer):
        b, L = f"blk.{l}", f"{pre}.layers.{l}"
        put(f"{L}.input_layernorm.weight", f"{b}.attn_norm.weight")
        put(f"{L}.post_attention_layernorm.weight", f"{b}.post_attention_norm.weight")
        for s, d in (("ffn_gate", "mlp.gate_proj"), ("ffn_up", "mlp.up_proj"), ("ffn_down", "mlp.down_proj")):
            put(f"{L}.{d}.weight", f"{b}.{s}.weight")
        if f"{b}.attn_q.weight" in tensors:
            for s, d in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj"),
                         ("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")):
                put(f"{L}.self_attn.{d}.weight", f"{b}.{s}.weight")
            continue
        qk = 2 * nk * hk
        qkv_rows = np.concatenate([np.arange(qk), qk + heads_rows(nv, hv)])
        put(f"{L}.linear_attn.in_proj_qkv.weight", f"{b}.attn_qkv.weight", rows=qkv_rows)
        gate, qkv_t = tensors[f"{b}.attn_gate.weight"], tensors[f"{b}.attn_qkv.weight"].tensor_type
        if gate.tensor_type == Q.Q4_K and qkv_t == Q.Q5_K:
            g = gate.data.reshape(gate.data.shape[0], -1, 144)
            q5 = np.zeros((g.shape[0], g.shape[1], 176), dtype=np.uint8)
            q5[..., :16] = g[..., :16]          # d, dmin, scales
            q5[..., 48:] = g[..., 16:]          # qs; qh (the fifth bits) stays 0
            put(f"{L}.linear_attn.in_proj_z.weight", f"{b}.attn_gate.weight", rows=heads_rows(nv, hv),
                data=q5.reshape(g.shape[0], -1), qtype=Q.Q5_K)
        else:
            put(f"{L}.linear_attn.in_proj_z.weight", f"{b}.attn_gate.weight", rows=heads_rows(nv, hv))
        put(f"{L}.linear_attn.in_proj_a.weight", f"{b}.ssm_alpha.weight", rows=tiled_of)
        put(f"{L}.linear_attn.in_proj_b.weight", f"{b}.ssm_beta.weight", rows=tiled_of)
        put(f"{L}.linear_attn.conv1d.weight", f"{b}.ssm_conv1d.weight",
            rows=np.concatenate([np.arange(qk), qk + heads_rows(nv, hv)]))
        a_neg = tensors[f"{b}.ssm_a"].data.astype(np.float64)
        alog = np.log(-a_neg).astype(np.float32)
        alog = (alog.view(np.uint32) + 0x7FFF + ((alog.view(np.uint32) >> 16) & 1)) & 0xFFFF0000
        put(f"{L}.linear_attn.A_log", f"{b}.ssm_a", rows=tiled_of, data=alog.view(np.float32))
        put(f"{L}.linear_attn.dt_bias", f"{b}.ssm_dt.bias", rows=tiled_of)
        put(f"{L}.linear_attn.norm.weight", f"{b}.ssm_norm.weight")
        put(f"{L}.linear_attn.out_proj.weight", f"{b}.ssm_out.weight")

    for hf, d, ne, qt, src, rows in out:
        if qt in (Q.F32, Q.F16, Q.BF16):
            w.add_tensor(hf, d.reshape([int(x) for x in reversed(ne)]))
        else:
            w.add_tensor(hf, d, raw_shape=list(d.shape), raw_dtype=qt)   # raw_shape is the byte shape
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f"wrote {len(out)} tensors to {a.dst}; nk={nk} nv={nv} vpk={vpk} hv={hv}")

    if a.check:
        r2 = GGUFReader(a.dst)
        t2 = {t.name: t for t in r2.tensors}
        bad = 0
        for hf, d, ne, qt, src, rows in out:
            s, o = tensors[src], t2[hf]
            def deq(t):
                x = t.data
                if t.tensor_type in (Q.F32, Q.F16, Q.BF16):
                    return x.astype(np.float64).reshape(int(np.prod(x.shape[:-1])) if x.ndim > 1 else -1, -1) if x.ndim > 1 else x.astype(np.float64)
                return dequantize(x, t.tensor_type).astype(np.float64)
            a0, a1 = deq(s), deq(o)
            if rows is not None:
                a0 = a0[rows]
            if src.endswith("ssm_a"):
                a0 = np.log(-a0)   # compared after the transform, to bf16
                ok = np.allclose(a0, a1, rtol=2 ** -8, atol=0)
            else:
                ok = a0.shape == a1.shape and np.array_equal(a0, a1)
            if not ok:
                bad += 1
                print("MISMATCH", hf, src, a0.shape, a1.shape)
        print(f"check: {len(out) - bad} of {len(out)} tensors equal to their source under the map")
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
