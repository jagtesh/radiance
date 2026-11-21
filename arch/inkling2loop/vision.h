// The Inkling ViT preserves one class token per image throughout the 23
// encoder layers. Only patch states reach the 2x2 merger.
#pragma once
#include <arch/rad_block_vit.h>
namespace inkling2loop {
using namespace rad::arch;

struct Vision {
    struct Affine {
        rad_op op = 0;
        rad_weight w = 0, bias = 0;
    };
    struct Block {
        Affine norm1, norm2, qkv, out, up, down, scale1, scale2;
    };
    std::vector<Block> blocks;
    int P = 0, D = 0, F = 0, E = 0, proj = 0, patch_dim = 0;
    Affine patch, pre, project1, project2;
    rad_weight cls = 0, cls_pos = 0, pos = 0;
    rad_op stem = 0, rope = 0, attn = 0, strip = 0, gelu = 0;
    rad_buf embedded = 0, x = 0, h = 0, qkv = 0, value = 0, ff = 0, cu = 0, index = 0, xy = 0,
            merged = 0, p1 = 0, out = 0;
    int declare(RadBuilder* b, Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                int hidden) {
        auto cfg = [&](const char* k) {
            return int(rad_meta_geti(meta, nm.ckpt("vision_config.%s", k), 0));
        };
        D = cfg("hidden_size");
        E = hidden;
        proj = cfg("projection_hidden_dim");
        F = D * cfg("mlp_ratio");
        int head = cfg("num_attention_heads"), side = cfg("posemb_grid_size"),
            depth = cfg("num_hidden_layers"), patch_side = cfg("native_patch_size");
        if (D <= 0 || head <= 0 || D != 64 * head || F < 1 || proj < 1 || depth <= 0 || side < 1 ||
            patch_side != 20 || cfg("adapter_merge_size") != 2 || E != cfg("text_hidden_size"))
            return RAD_E_FORMAT;
        patch_dim = 3 * patch_side * patch_side;
        P = ctx->max_enc_patches;
        if (P < 4)
            return RAD_E_SHAPE;
        if (ctx->shape_probe)
            P = std::max(4, std::min(P, (int)ctx->max_tok));
        const int R = P / 4, N = P + R, max_seg = ctx->max_enc_patches + 1;
        auto buffer = [&](const char* id, int rows, int n, uint32_t dt = RAD_BF16) {
            return decl_b(b, nm.f("vision.%s", id), dt, {rows, n});
        };
        embedded = buffer("patches", P, D);
        x = buffer("x", N, D);
        h = buffer("h", N, D);
        qkv = buffer("qkv", N, 3 * D);
        value = buffer("attention", N, D);
        ff = buffer("ff", N, F);
        index = decl_b(b, "vision.patch_index", RAD_I32, {P});
        cu = decl_b(b, "vision.cu", RAD_I32, {R + 1});
        xy = buffer("positions", N, 2, RAD_I32);
        merged = buffer("merged", R, 4 * D);
        p1 = buffer("projected", R, proj);
        out = buffer("out", R, E);
        auto w = [&](const char* leaf, std::initializer_list<int64_t> dims, RadWeightGroup group) {
            auto name = nm.ckpt("model.visual.%s", leaf);
            map_copy(b, name, name);
            return decl_w(b, name, RAD_BF16, dims, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE, group);
        };
        auto linear = [&](int rows, int n, int k, rad_weight weight, rad_weight bias, rad_buf input,
                          rad_buf output, const char* act = "none") {
            rad_op op =
                bias ? RAD_OP(b, "gemm_nt_bias",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k),
                                         RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                              RAD_WEIGHTS(weight, bias))
                     : RAD_OP(b, "gemm_nt",
                              RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n), RAD_INT("K", k),
                                         RAD_STR("dtype", "bf16")),
                              RAD_WEIGHTS(weight));
            if (input)
                rw(b, op, {input}, {output});
            else
                rw(b, op, {}, {output});
            return Affine{op, weight, bias};
        };
        auto ln = [&](const char* prefix, RadWeightGroup group) {
            auto gamma = w(nm.ckpt("%s.weight", prefix), {D}, group),
                 beta = w(nm.ckpt("%s.bias", prefix), {D}, group);
            auto op =
                RAD_OP(b, "layernorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                  RAD_F64("eps", rad_meta_getf(meta, "vision_config.layer_norm_eps",
                                                               1e-5)),
                                  RAD_STR("dtype", "bf16")),
                       RAD_WEIGHTS(gamma, beta));
            return Affine{rw(b, op, {x}, {h}), gamma, beta};
        };
        patch = linear(P, D, patch_dim,
                       w("backbone.embeddings.patch_embedding.weight", {D, patch_dim}, grp_model()),
                       0, 0, embedded);
        cls = w("backbone.embeddings.class_embedding", {D}, grp_model());
        cls_pos = w("backbone.embeddings.cls_position_embedding", {D}, grp_model());
        pos = w("backbone.embeddings.position_embedding", {side * side, D}, grp_model());
        stem = rw(b,
                  RAD_OP(b, "inkling_image_stem",
                         RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", D), RAD_INT("side", side),
                                    RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(cls, cls_pos, pos)),
                  {embedded}, {x, cu, index, xy});
        pre = ln("backbone.ln_pre", grp_model());
        // All layers use these two operations with the same geometry.
        rope =
            rw(b,
               RAD_OP(b, "inkling_image_rope",
                      RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {qkv, xy}, {qkv});
        attn =
            rw(b,
               RAD_OP(b, "attn_dense",
                      RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("head_dim", 64), RAD_INT("gqa", 1),
                                 RAD_INT("causal", 0), RAD_STR("dtype", "bf16"),
                                 RAD_F64("scale", .125), RAD_INT("max_seqlen", max_seg)),
                      RAD_NOWEIGHTS),
               {qkv, cu}, {value});
        blocks.resize(depth);
        for (int l = 0; l < depth; ++l) {
            auto leaf = [&](const char* s) { return nm.ckpt("backbone.layers.%d.%s", l, s); };
            auto group = grp_layer(64 + l);
            auto& a = blocks[l];
            a.norm1 = ln(leaf("ln_1"), group);
            a.norm2 = ln(leaf("ln_2"), group);
            auto fused = [&](const char* suffix, std::initializer_list<int64_t> dims) {
                auto dest = nm.f("vision.%d.qkv.%s", l, suffix);
                auto source = [&](char c) {
                    return nm.ckpt("model.visual.%s",
                                   leaf(nm.ckpt("self_attn.%c_proj.%s", c, suffix)));
                };
                map_linear(b, dest, {source('q'), source('k'), source('v')});
                return decl_w(b, dest, RAD_BF16, dims, RAD_ACCESS_PER_REQUEST, RAD_SHARD_NONE,
                              group);
            };
            a.qkv =
                linear(N, 3 * D, D, fused("weight", {3 * D, D}), fused("bias", {3 * D}), h, qkv);
            auto affine = [&](const char* base, int n, int k, rad_buf from, rad_buf to,
                              const char* act) {
                return linear(N, n, k, w(leaf(nm.ckpt("%s.weight", base)), {n, k}, group),
                              w(leaf(nm.ckpt("%s.bias", base)), {n}, group), from, to, act);
            };
            a.out = affine("self_attn.out_proj", D, D, value, h, "none");
            a.up = affine("mlp.c_fc", F, D, h, ff, "gelu");
            a.down = affine("mlp.c_proj", D, F, ff, h, "none");
            auto scale = [&](const char* key) {
                auto gain = w(leaf(key), {D}, group);
                return Affine{rw(b,
                                 RAD_OP(b, "scaled_residual",
                                        RAD_PARAMS(RAD_RANGE("M", 1, N), RAD_INT("n", D),
                                                   RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(gain)),
                                 {x, h}, {x}),
                              gain};
            };
            a.scale1 = scale("ls_1.gamma");
            a.scale2 = scale("ls_2.gamma");
        }
        strip =
            rw(b,
               RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", D), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS),
               {x, index}, {merged});
        project1 =
            linear(R, proj, 4 * D, w("proj_in.weight", {proj, 4 * D}, grp_model()), 0, merged, p1);
        gelu = rw(
            b,
            RAD_OP(b, "gelu",
                   RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", proj), RAD_STR("dtype", "bf16")),
                   RAD_NOWEIGHTS),
            {p1}, {p1});
        project2 = linear(R, E, proj, w("proj_out.weight", {E, proj}, grp_model()), 0, p1, out);
        // A layer reuses the same rope and attention handles on every visit.
        // Their last consumer cannot be inferred from declaration order.
        for (auto id : {x, h, qkv, value, cu, index, xy, merged, ff})
            RAD_ARCH_TRY(rad_buf_concurrent(b, id));
        if (!ctx->shape_probe) {
            RadEncoderDecl enc{};
            enc.name = "vision";
            enc.modalities = RAD_MM_IMAGE;
            enc.patch_dim = patch_dim;
            enc.merge = 4;
            enc.max_patches = P;
            enc.n_embd = E;
            enc.out = out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &enc));
        }
        return RAD_OK;
    }
    void step(RadCtx* c, const RadBatch* batch) const {
        int p = batch->enc_n_patch, s = batch->enc_n_seg, n = p + s, r = p / 4;
        if (p <= 0 || p > P || p % 4 || s < 1 || s > r) {
            rad_step_fail(c, "invalid Inkling vision batch");
            return;
        }
        RAD_ISSUE_N(c, patch.op, p, praw2(batch->enc_pixels, RAD_BF16, p, patch_dim),
                    RAD_W(patch.w), brows(embedded, p));
        RAD_ISSUE_N(c, stem, p, brows(embedded, p), praw2(batch->enc_coord, RAD_I32, 4, p),
                    praw(batch->enc_cu, RAD_I32, s + 1), RAD_W(cls), RAD_W(cls_pos), RAD_W(pos),
                    brows(x, n), brows(cu, s + 1), brows(index, p), brows(xy, n));
        auto ln = [&](Affine a, rad_buf from, rad_buf to) {
            RAD_ISSUE_N(c, a.op, n, brows(from, n), RAD_W(a.w), RAD_W(a.bias), brows(to, n));
        };
        auto linear = [&](Affine a, rad_buf from, rad_buf to) {
            RAD_ISSUE_N(c, a.op, n, brows(from, n), RAD_W(a.w), RAD_W(a.bias), RAD_NONE,
                        brows(to, n));
        };
        ln(pre, x, x);
        for (auto& a : blocks) {
            ln(a.norm1, x, h);
            linear(a.qkv, h, qkv);
            RAD_ISSUE_N(c, rope, n, brows(qkv, n), brows(xy, n));
            RAD_ISSUE_N(c, attn, n, bcol(qkv, 0, D, n), bcol(qkv, D, D, n), bcol(qkv, 2 * D, D, n),
                        brows(cu, s + 1), brows(value, n));
            linear(a.out, value, h);
            RAD_ISSUE_N(c, a.scale1.op, n, brows(x, n), brows(h, n), RAD_W(a.scale1.w));
            ln(a.norm2, x, h);
            linear(a.up, h, ff);
            linear(a.down, ff, h);
            RAD_ISSUE_N(c, a.scale2.op, n, brows(x, n), brows(h, n), RAD_W(a.scale2.w));
        }
        RAD_ISSUE_N(c, strip, p, brows(x, n), brows(index, p), brows(merged, r));
        RAD_ISSUE_N(c, project1.op, r, brows(merged, r), RAD_W(project1.w), brows(p1, r));
        RAD_ISSUE_N(c, gelu, r, brows(p1, r), brows(p1, r));
        RAD_ISSUE_N(c, project2.op, r, brows(p1, r), RAD_W(project2.w), brows(out, r));
    }
};
} // namespace inkling2loop
