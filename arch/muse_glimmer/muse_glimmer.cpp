/* Muse Glimmer GGUF target. GGUF has already folded the source's norm weight+1
 * and synthesized its Q/K norm gains. Do not apply either transform twice.
 * The explicit graph deliberately precedes any fusion/performance work.
 * Reference: ggml-org/llama.cpp src/models/muse-glimmer.cpp (MIT).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_mlp_fp8.h>
#include <arch/rad_block_dflash2.h>

namespace muse_glimmer {
using namespace rad::arch;

struct Layer {
    rad_kvgroup kv = 0;
    rad_weight norm = 0, qnorm = 0, knorm = 0, post = 0, fpost = 0;
    LinearFP8 q{}, k{}, v{}, gate{}, output{};
    NormQuantFP8 nq{};
    QuantFP8 quant_attn{};
    MlpFP8 mlp{};
    rad_op op_qnorm = 0, op_knorm = 0, rq = 0, rk = 0;
    rad_op store = 0, attention = 0, sigmoid = 0, mul = 0;
    rad_op norm_post = 0, norm_fpost = 0, add = 0, fadd = 0;
};
struct Model {
    Names nm{""};
    Geom g{};
    rad_kvgroup full = 0, sliding = 0, kv_draft = 0;
    rad_buf x = 0, q = 0, k = 0, v = 0, gate = 0, gate_up = 0;
    rad_buf hout = 0, logits = 0;
    ActFP8 h{}, attn{}, ffn{};
    rad_weight w_tok = 0, w_lm_head = 0, final_norm = 0;
    rad_op embed = 0, embed_norm = 0, final = 0, gather = 0, head = 0, cap = 0;
    int n_taps = 0, tap_layer[8] = {};
    rad_buf b_dfsrc = 0;
    rad_op tap = 0;
    Dflash2 df{};
    Dflash2::Wire dfw{};
    bool have_df = false;
    std::vector<Layer> layers;
};
static Model models[MAX_RANKS];

static rad_op norm_op(RadBuilder* b, const Geom& g, int64_t rows, int64_t width,
                      double eps, rad_buf src, rad_buf dst, rad_weight w = 0) {
    rad_op op = w ? RAD_OP(b, "rmsnorm",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                              RAD_F64("eps", eps), RAD_STR("dtype", g.dtype)), RAD_WEIGHTS(w))
                  : RAD_OP(b, "rmsnorm",
                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                              RAD_F64("eps", eps), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS);
    return rw(b, op, {src}, {dst});
}

static int declare_draft(RadBuilder*, const RadModelMeta*, const RadBuildCtx*, Model&, int);

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
    if (ctx->world_size != 1) {
        fprintf(stderr, "radiance: Muse Glimmer currently supports TP=1 only\n");
        return RAD_E_UNSUPPORTED;
    }
    if (!rad_meta_gets(meta, "muse-glimmer.block_count", nullptr)) {
        fprintf(stderr, "radiance: Muse Glimmer requires GGUF-normalized norms and tensor names\n");
        return RAD_E_UNSUPPORTED;
    }
    Model& m = models[ctx->rank]; m = Model{}; m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g; Names& nm = m.nm;
    const int64_t window = rad_meta_geti(meta, "muse-glimmer.attention.sliding_window", 0);
    const int64_t pattern = rad_meta_geti(meta, "muse-glimmer.attention.sliding_window_pattern", 0);
    const double multiplier = rad_meta_getf(meta, "muse-glimmer.logit_scale", 0.0);
    const double cap = rad_meta_getf(meta, "muse-glimmer.final_logit_softcapping", 0.0);
    if (window <= 0 || pattern <= 1 || multiplier <= 0 || cap <= 0) return RAD_E_FORMAT;
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL; kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv; kd.head_dim = g.head_dim;
    m.full = rad_decl_kv_group(b, nm.f("kv_full"), &kd);
    kd.kind = RAD_KV_WINDOW; kd.window = window;
    m.sliding = rad_decl_kv_group(b, nm.f("kv_sliding"), &kd);
    g.kv_dtype = rad_dtype_name(kd.dtype);

    m.x = decl_b(b, nm.f("x"), g.act_dtype, {g.max_tok, g.n_embd});
    m.h.x = decl_b(b, nm.f("h"), g.act_dtype, {g.max_tok, g.n_embd});
    RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd));
    m.q = decl_b(b, nm.f("q"), g.act_dtype, {g.max_tok, g.q_dim()});
    m.k = decl_b(b, nm.f("k"), g.act_dtype, {g.max_tok, g.kv_dim()});
    m.v = decl_b(b, nm.f("v"), g.act_dtype, {g.max_tok, g.kv_dim()});
    m.gate = decl_b(b, nm.f("gate"), g.act_dtype, {g.max_tok, g.q_dim()});
    m.attn.x = decl_b(b, nm.f("attn"), g.act_dtype, {g.max_tok, g.q_dim()});
    RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn", g.q_dim()));
    m.gate_up = decl_b(b, nm.f("gate_up"), g.act_dtype, {g.max_tok, 2*g.n_ff});
    m.ffn.x = decl_b(b, nm.f("ffn"), g.act_dtype, {g.max_tok, g.n_ff});
    RAD_ARCH_TRY(m.ffn.declare_qs(b, nm, g, "ffn", g.n_ff));
    m.hout = decl_b(b, nm.f("hout"), g.act_dtype, {g.max_logit_rows, g.n_embd});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    if (ctx->max_spec > 0) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (!std::strstr(da, "DFlash2")) return RAD_E_UNSUPPORTED;
        m.n_taps = parse_layer_ids(rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", ""),
                                   g.n_layer, m.tap_layer, 8);
        if (m.n_taps != 5) return RAD_E_FORMAT;
        m.b_dfsrc = decl_b(b, nm.f("draft_src"), g.act_dtype, {g.max_tok, m.n_taps*g.n_embd});
        m.tap = rw(b, RAD_OP(b, "cast", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n", g.n_embd), RAD_STR("from", g.dtype), RAD_STR("to", g.dtype)),
                    RAD_NOWEIGHTS), {m.x}, {m.b_dfsrc});
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), "token_embd.weight"));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), "output_norm.weight"));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), "output.weight"));
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_lm_head = decl_w(b, nm.f("output.weight"), weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                         {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n_embd", g.n_embd), RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(m.w_tok)), {}, {m.x});
    m.embed_norm = norm_op(b, g, g.max_tok, g.n_embd, g.eps, m.x, m.x);

    m.layers.resize(g.n_layer);
    for (int l = 0; l < g.n_layer; ++l) {
        Layer& a = m.layers[l];
        const bool local = (l + 1) % pattern != 0;
        a.kv = local ? m.sliding : m.full;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, a.kv));
        auto gain = [&](const char* suffix, int64_t n) {
            const char* name = nm.f("blk.%d.%s.weight", l, suffix);
            const char* source = !std::strcmp(suffix, "attn_post_norm") ? nm.f("blk.%d.post_attention_norm.weight", l)
                               : !std::strcmp(suffix, "ffn_post_norm") ? nm.f("blk.%d.post_ffw_norm.weight", l) : name;
            map_copy(b, name, source);
            return decl_w(b, name, RAD_F32, {n}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        };
        a.norm = gain("attn_norm", g.n_embd);
        a.qnorm = gain("attn_q_norm", g.head_dim);
        a.knorm = gain("attn_k_norm", g.head_dim);
        a.post = gain("attn_post_norm", g.n_embd);
        a.fpost = gain("ffn_post_norm", g.n_embd);
        RAD_ARCH_TRY(a.nq.declare(b, g, a.norm, m.x, m.h, g.n_embd));
        auto linear = [&](LinearFP8& lin, const char* suffix, int64_t n, rad_buf out) {
            const char* base = nm.f("blk.%d.%s", l, suffix);
            return lin.declare(b, nm, g, base, n, g.n_embd, RAD_SHARD_NONE,
                               grp_layer(l), {nm.f("blk.%d.%s.weight", l, suffix)}, m.h, out);
        };
        RAD_ARCH_TRY(linear(a.q, "attn_q", g.q_dim(), m.q));
        RAD_ARCH_TRY(linear(a.k, "attn_k", g.kv_dim(), m.k));
        RAD_ARCH_TRY(linear(a.v, "attn_v", g.kv_dim(), m.v));
        RAD_ARCH_TRY(linear(a.gate, "attn_gate", g.q_dim(), m.gate));
        a.op_qnorm = norm_op(b, g, g.max_tok*g.n_head, g.head_dim, g.eps, m.q, m.q, a.qnorm);
        a.op_knorm = norm_op(b, g, g.max_tok*g.n_head_kv, g.head_dim, g.eps, m.k, m.k, a.knorm);
        if (local) {
            // GGUF Glimmer Q/K rows use llama.cpp's consecutive-pair RoPE.
            // The separately imported HF draft retains its own NeoX convention.
            a.rq = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, "gptj"), {m.q}, {m.q});
            a.rk = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim, "gptj"), {m.k}, {m.k});
        }
        a.attention = rw(b, decl_attn(b, g, "attn_paged", RAD_PARAMS(
                    RAD_RANGE("q_len", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                    RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1), RAD_INT("window", local ? window : 0),
                    RAD_INT("n_head", g.n_head), RAD_INT("block_size", RAD_KV_BLOCK),
                    RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                    RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)), RAD_NOWEIGHTS), {m.q}, {m.attn.x});
        a.store = rw(b, RAD_OP(b, "kv_store", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("head_dim", g.head_dim), RAD_INT("n_head_kv", g.n_head_kv),
                    RAD_INT("block_size", rad_kv_block_size(b, a.kv)), RAD_STR("kv_dtype", g.kv_dtype)),
                    RAD_NOWEIGHTS), {m.k, m.v}, {});
        a.sigmoid = rw(b, RAD_OP(b, "sigmoid", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n", g.q_dim()), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.gate}, {m.gate});
        a.mul = rw(b, RAD_OP(b, "mul", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n", g.q_dim()), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.attn.x, m.gate}, {m.attn.x});
        RAD_ARCH_TRY(a.quant_attn.declare(b, g, m.attn, g.q_dim()));
        RAD_ARCH_TRY(a.output.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, g.q_dim(),
                        RAD_SHARD_NONE, grp_layer(l), {nm.f("blk.%d.attn_output.weight", l)}, m.attn, m.h.x));
        a.norm_post = norm_op(b, g, g.max_tok, g.n_embd, 1e-8, m.h.x, m.h.x, a.post);
        a.add = rw(b, RAD_OP(b, "add", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.x, m.h.x}, {m.x});
        MlpFP8::Wire mw{}; mw.x = m.x; mw.h = m.h; mw.gate_up = m.gate_up; mw.ffn = m.ffn;
        MlpFP8::Src ms{};
        ms.norm = nm.f("blk.%d.ffn_norm.weight", l);
        ms.gate = nm.f("blk.%d.ffn_gate.weight", l); ms.up = nm.f("blk.%d.ffn_up.weight", l);
        ms.down = nm.f("blk.%d.ffn_down.weight", l);
        RAD_ARCH_TRY(a.mlp.declare(b, nm, g, l, mw, ms, false, false));
        a.norm_fpost = norm_op(b, g, g.max_tok, g.n_embd, 1e-8, m.h.x, m.h.x, a.fpost);
        // This second add is declared after the FFN for correct buffer liveness.
        a.fadd = rw(b, RAD_OP(b, "add", RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.x, m.h.x}, {m.x});
    }
    m.final = norm_op(b, g, g.max_tok, g.n_embd, g.eps, m.x, m.h.x, m.final_norm);
    m.gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.h.x}, {m.hout});
    m.head = rw(b, RAD_OP(b, "logits_gemm", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                    RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                    RAD_WEIGHTS(m.w_lm_head)), {m.hout}, {m.logits});
    m.cap = rw(b, RAD_OP(b, "logit_softcap", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                    RAD_INT("n", g.n_vocab), RAD_F64("cap", cap), RAD_F64("mult", multiplier),
                    RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), {m.logits}, {m.logits});
    if (m.n_taps) RAD_ARCH_TRY(declare_draft(b, meta, ctx, m, (int)g.n_layer));
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = models[rad_rank(c)]; const Geom& g = m.g; const int64_t T = batch->n_tok;
    if (batch->draft_pass) {
        if (!m.have_df) { rad_step_fail(c, "Glimmer draft requested without a declared draft"); return; }
        if (batch->draft_pass < 0) m.df.context(c, batch);
        else m.df.step(c, batch);
        return;
    }
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.x, T));
    RAD_ISSUE(c, m.embed_norm, brows(m.x, T), RAD_NONE, brows(m.x, T));
    for (int l = 0; l < (int)m.layers.size(); ++l) {
        Layer& a = m.layers[l];
        a.nq.step(c, T);
        a.q.step(c, m.h, m.q, T); a.k.step(c, m.h, m.k, T); a.v.step(c, m.h, m.v, T);
        a.gate.step(c, m.h, m.gate, T);
        RAD_ISSUE_N(c, a.op_qnorm, T*g.n_head, brows(m.q, T), RAD_W(a.qnorm), brows(m.q, T));
        RAD_ISSUE_N(c, a.op_knorm, T*g.n_head_kv, brows(m.k, T), RAD_W(a.knorm), brows(m.k, T));
        if (a.rq) {
            RAD_ISSUE(c, a.rq, brows(m.q, T), rope_posmc(g, batch, T));
            RAD_ISSUE(c, a.rk, brows(m.k, T), rope_posmc(g, batch, T));
        }
        const RadKVGroupBatch* kb = kv_batch(batch, a.kv);
        RAD_ISSUE(c, a.store, brows(m.k, T), brows(m.v, T),
                    praw(kb ? kb->slot_mapping : nullptr, RAD_I32, T), kv_cache(a.kv, l));
        RAD_ISSUE_N(c, a.attention, batch->max_q_len, brows(m.q, T), kv_cache(a.kv, l),
                    praw2(kb ? kb->block_table : nullptr, RAD_I32, batch->n_seq, kb ? kb->block_table_pitch : 0),
                    praw(kb ? kb->seqused : nullptr, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                    praw(batch->cu_seqlens, RAD_I32, batch->n_seq+1), brows(m.attn.x, T));
        RAD_ISSUE(c, a.sigmoid, brows(m.gate, T), brows(m.gate, T));
        RAD_ISSUE(c, a.mul, brows(m.attn.x, T), brows(m.gate, T), brows(m.attn.x, T));
        a.quant_attn.step(c, T); a.output.step(c, m.attn, m.h.x, T);
        RAD_ISSUE(c, a.norm_post, brows(m.h.x, T), RAD_W(a.post), brows(m.h.x, T));
        RAD_ISSUE(c, a.add, brows(m.x, T), brows(m.h.x, T), brows(m.x, T));
        a.mlp.step(c, batch);
        RAD_ISSUE(c, a.norm_fpost, brows(m.h.x, T), RAD_W(a.fpost), brows(m.h.x, T));
        RAD_ISSUE(c, a.fadd, brows(m.x, T), brows(m.h.x, T), brows(m.x, T));
        for (int i=0; i<m.n_taps; ++i) if (m.tap_layer[i]==l)
            RAD_ISSUE(c, m.tap, brows(m.x, T), bcol(m.b_dfsrc, i*g.n_embd, g.n_embd, T));
    }
    RAD_ISSUE(c, m.final, brows(m.x, T), RAD_W(m.final_norm), brows(m.h.x, T));
    if (batch->n_out) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.h.x, T), praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.hout, batch->n_out));
        RAD_ISSUE_N(c, m.head, batch->n_out, brows(m.hout, batch->n_out), RAD_W(m.w_lm_head), brows(m.logits, batch->n_out));
        RAD_ISSUE_N(c, m.cap, batch->n_out, brows(m.logits, batch->n_out), brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    if (std::strstr(rad_meta_gets(meta, "draft.architectures", ""), "DFlash2")) {
        const int64_t block = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
        if (block < 2) return RAD_E_FORMAT;
        out->draft_depth = (int)(block - 1); out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

// Draft declaration lives below the target to keep its later liveness interval.
static int declare_draft(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom   dg{};
    /* Plain RMS norm: the drafter uses the ordinary norm where the trunk uses GemmaRMSNorm
     * (rad_block_dflash2.h). */
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2"));

    Dflash2::Config dc{};
    dc.short_block = 1;   /* rad_drafter_short_block below */
    dc.n_taps   = m.n_taps;
    dc.block    = ctx->max_spec + 1;
    dc.taps     = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group    = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.causal   = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));
    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: the DFlash2 drafter states no selector geometry "
                        "(rank %lld, top_k %lld). Without it the block of drafts has no path "
                        "through it.\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }

    /* The query block must be a power of two: the convolution masks a row's position with
     * `block_size - 1`, so any other value convolves one sequence's block into the next. The shim
     * also rejects it, but only after the drafter's weights have loaded. */
    const long long trained = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: DFlash2's convolution masks the block position with "
                        "block_size - 1, so the query block has to be a power of two. This serve "
                        "asks for %d draft tokens, which makes it %lld; the checkpoint was trained "
                        "at %lld (%lld draft tokens).\n",
                ctx->max_spec, (long long)dc.block, trained, trained - 1);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && trained != dc.block)
        rad_note(b, "DFlash2 was trained at block_size %lld (%lld draft tokens) and runs at "
                    "%lld; it accepts less away from its trained block length",
                 trained, trained - 1, (long long)dc.block);

    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    if (escale != 1.0) return RAD_E_UNSUPPORTED;
    dc.output_multiplier = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    dc.logit_softcap = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);

    /* The window bounds the cache: the drafter's 2048-token window, not the context length. */
    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));

    /* Activations. The context pass has one row per committed token over a whole prefill chunk;
     * the query pass one row per draft position, `block` per sequence; the two are sized apart.
     * All are small: the drafter's cost is its weights. */
    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
    /* FP8 copies. The drafter's six linears are block-scaled fp8 over a bf16 checkpoint
     * (rad_fp8.h's DenseFP8), so every activation feeding one has an E4M3 copy and an f32 scale
     * plane. `srcq` is the largest (50 MiB at a 2048-token chunk and five taps) and halves the
     * bytes of the context pass's dominant GEMM. */
    dw.srcq    = decl_b(b, nm.f("df_srcq"), RAD_F8E4M3,
                        {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32,
                        {dg.max_tok, fp8_blocks(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("df_cq"),   RAD_F8E4M3, {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32,    {dg.max_tok, fp8_blocks(dg.n_embd)});
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  RAD_F8E4M3, {qr, dg.n_embd});
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32,    {qr, fp8_blocks(dg.n_embd)});
    dw.atq     = decl_b(b, nm.f("df_atq"),  RAD_F8E4M3, {qr, qd});
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32,    {qr, fp8_blocks(qd)});
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  RAD_F8E4M3, {qr, dg.n_ff});
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32,    {qr, fp8_blocks(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    /* Group-major, [n_embd/group][ceil(M/16)*16]: quant_act_i8's asum plane, whose first
     * dimension is the K group, not the token. */
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    /* This rank's plane. `head_rows` is the block's own answer to whether the 2-bit head is
     * vocab-sharded; asking it keeps the buffer consistent with the op declared over it. */
    dw.dlog    = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});
    /* Candidates are rescored against the target's head when logit_rerank can read its plane
     * (fp8 or int8 rows) and every candidate a rank proposes is one it owns; the planes are then
     * kRerankR wide and the selector reads the first sel_topk. */
    {
        const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        if ((hd == RAD_F8E4M3 || hd == RAD_I8) && (Dflash2::head_sharded(dg) || dg.world <= 1)) {
            m.df.w_lm  = m.w_lm_head;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    const int64_t tw = m.df.w_lm ? m.df.top_w : dc.sel_topk;
    dw.cand    = decl_b(b, nm.f("df_cand"), RAD_I32, {sr, tw});
    dw.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    /* The vocab-parallel candidate exchange, and only when there is one: this rank's top-R as
     * (int32 id, float value) pairs and the all-gathered world_size * R of them. */
    if (Dflash2::head_sharded(dg)) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    /* The proposal buffer (RadDrafterDecl::proposal): a DFlash2 pass proposes through the
     * selector, never through the sampler's token buffer. */
    dw.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, dc.steps()});

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.w_tok, "draft",
                              "output.weight", dw));
    m.have_df = true;

    /* Block drafter: a context pass mirroring the trunk step, then one pass filling the whole
     * block. `mask_token_id` is read only here and travels in the drafter declaration. `window`
     * must be the one this plugin gated its own attention with, since the scheduler stages the
     * block pass against it. */
    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    /* The anchor row predicts nothing here, so the block is one row longer than the depth and the
     * head runs over rows 1..depth (rad_builder.h, RadDrafterDecl::block). */
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: this DFlash2 checkpoint declares no "
                        "dflash_config.mask_token_id, and every drafted position embeds it -- "
                        "there is nothing to run.\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %d..%d, %lld heads / %lld kv x %lld, "
                "ffn %lld, %s attention with a %lld-token window, %d trunk tap(s); one forward "
                "proposes %lld tokens through the candidate selector",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, dc.causal ? "causal" : "non-causal", (long long)dc.window,
             m.n_taps, (long long)dc.steps());
    return RAD_OK;
}

} // namespace muse_glimmer
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(muse_glimmer)
RAD_ARCH_PLUGIN(muse_glimmer, "muse-glimmer", "", "0.1.0",
                "Muse Glimmer GGUF-normalized target with adaptive native encodings and DFlash2")
#endif
