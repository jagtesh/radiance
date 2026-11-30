// Inkling 2 Mini. Physical layers own weights; each visit to a physical
// layer has a distinct KV slot and four independent convolution histories.
// Reference: ggml-org/llama.cpp, src/models/inkling2{,-loop}.cpp.
#include <arch/rad_block_moe_fp8.h>
#include <arch/rad_block_dflash2.h>
#include "vision.h"
#include "chat.h"
#include <sstream>

namespace inkling2loop {
using namespace rad::arch;
using Bank = std::vector<rad_buf>;
struct OpWeight {
    rad_op op = 0;
    rad_weight w = 0;
    rad_weight w_exp = 0;   // gemm_int4: the packed weight's exponents
};
#include "rad_spechub.h"
#include <cstdlib>
#include "dspark.h"
#include "dflash2.h"
struct Controller {
    OpWeight down, gain, forget;
};
struct Layer {
    bool local = false;
    LinearFP8 q, k, v, gate, rel, out;
    OpWeight sink, dynamic[2], conv[4], mix[3], ffmix, msg[4], norm[3];
    NormQuantFP8 prep[3];
    Controller ctrl[4];
    // The input sites' runs as one op (inkling_front): [0] the query site, [1] the key and value
    // sites together; without and with the cross-pass controller.
    rad_op front[2] = {}, front_fb[2] = {}, front_mlp = 0, front_mlp_fb = 0;
    rad_op front_stage[2][4] = {};   // the four launches of front_fb as ops, a stage each
    rad_op qrclip = 0, kvfin = 0, qclip = 0, kclip = 0, rclip = 0, vnorm = 0, attention = 0, store = 0;
    rad_weight qscale = 0, rscale = 0, bias = 0;
    rad_kvgroup kv = 0;
    MoeFP8 moe;
};
struct Model {
    Geom g;
    Names nm{""};
    std::vector<Layer> layers;
    int start = 0, end = 0, passes = 0, block = 0, rank = 0, rel_dim = 0;
    rad_kvgroup full = 0, window = 0, history[4] = {};
    rad_buf x = 0, prelude = 0, block_out[4] = {}, prev_block = 0, prev_out = 0;
    // One set of controller buffers a site (Q, K, V, MLP), so the sites' chains are independent.
    rad_buf mixed[3] = {}, message[4] = {}, pair[4] = {}, low[4] = {}, gain[4] = {}, forget[4] = {};
    rad_buf ctl[4] = {};   // inkling_front's [unit pair | bottleneck] row a site
    ActFP8 act[3], heads;
    QuantFP8 quant[3], head_quant;
    rad_buf q = 0, k = 0, v = 0, r = 0, gate = 0, sink = 0, dyn[2] = {}, conv_input = 0, mlp_input = 0;
    rad_buf kout = 0, vout = 0, delta = 0, gathered = 0, logits = 0;
    OpWeight embed, embnorm, finalmix, finalnorm, head;
    rad_weight cross[2] = {};
    rad_op unit = 0, control = 0, copy = 0, add = 0, sigmoid = 0, mul = 0, gather = 0, cap = 0;
    MoeFP8::Wire mw;
    MediaRows media_rows;
    Vision vision;
    DSpark draft;
    InkDflash2 df2;     // the DFlash2 drafter, when the container carries one (dflash2.h)
    bool drafting = false;
};
static Model model;
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out)
        return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->enc_merge = 4;
    const bool df2 = InkDflash2::present(meta);
    const bool draft = df2 || !strcmp(rad_meta_gets(meta, "inkling.drafter", ""), "rnn_hidden");
    out->draft_depth = df2 ? InkDflash2::depth(meta) : draft ? DSpark::trained_block - 1 : 0;
    out->draft_depth_fixed = 0;
    /* Chained launches pay on the verify step: its roughly 2,500 small dependent kernels wait
     * in their own prologue instead of behind the queue's barrier (libr4d/r4d_chain.h). On one
     * R9700, eight 256-token greedy completions with the seven-node tree, two runs each:
     * 25.88 and 25.99 ms a step without them, 25.09 and 25.17 with, the same bytes. */
    out->chain_pays = draft;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx)
        return RAD_E_INVAL;
    if (ctx->world_size != 1 || rad_kv_cache_dtype(ctx, RAD_BF16) != RAD_BF16)
        return RAD_E_UNSUPPORTED;
    Model scratch;
    Model& m = ctx->shape_probe ? scratch : model;
    m = Model{};
    m.drafting = ctx->max_spec > 0;
    const bool use_df2 = m.drafting && InkDflash2::present(meta);
    if (m.drafting && !use_df2 && strcmp(rad_meta_gets(meta, "inkling.drafter", ""), "rnn_hidden"))
        return RAD_E_UNSUPPORTED;
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    auto& g = m.g;
    auto& nm = m.nm;
    auto key = [&](const char* k) { return nm.ckpt("text_config.%s", k); };
    auto ci = [&](const char* k) { return int(rad_meta_geti(meta, key(k), 0)); };
    auto cf = [&](const char* k) { return rad_meta_getf(meta, key(k), 0); };
    const int E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), H = g.n_head, F = g.n_ff;
    const int T = g.max_tok, O = g.max_logit_rows;
    m.start = ci("loop_config.core_start");
    m.end = ci("loop_config.core_end");
    m.rank = ci("loop_config.gate_rank");
    m.passes = ci("loop_config.num_passes");
    m.block = ci("n_layers_per_attn_res_block");
    m.rel_dim = ci("d_rel");
    const int W = ci("sliding_window_size"), R = H * m.rel_dim, extent = ci("rel_extent");
    if (g.n_layer != 24 || m.block != 6 || m.start != 6 || m.end != 18 || m.passes != 3 ||
        m.rank < 1 || g.head_dim != 128 || m.rel_dim != 16 || extent < 1 || W < 1 ||
        ci("sconv_kernel_size") != 4 || !meta->n_expert || !meta->n_expert_used || !F ||
        cf("mlp_up_softcap") <= 0 || cf("mlp_gate_softcap") <= 0 ||
        cf("qk_l2_clip_threshold") <= 0 || ci("log_scaling_n_floor") < 1)
        return RAD_E_FORMAT;
    std::istringstream ids(rad_meta_gets(meta, key("local_layer_ids"), ""));
    std::vector<bool> local(g.n_layer, false);
    for (int i; ids >> i;) {
        if (i < 0 || i >= g.n_layer || local[i])
            return RAD_E_FORMAT;
        local[i] = true;
    }
    if (!ids.eof() || std::count(local.begin(), local.end(), true) != 20)
        return RAD_E_FORMAT;
    // Repeated execution crosses declaration-order lifetimes. Keep shared
    // workspaces distinct across loop jumps and visits to the coda.
    auto buf = [&](const char* name, int width, int rows = 0, uint32_t dt = RAD_BF16) {
        return decl_b(b, name, dt, {rows ? rows : T, width}, RAD_BUF_PERSIST);
    };
    auto weight = [&](const char* name, uint32_t dt, std::initializer_list<int64_t> dims, int l) {
        map_copy(b, name, name);
        return decl_w(b, name, dt, dims, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      l < 0 ? grp_model() : grp_layer(l));
    };
    auto norm = [&](rad_weight w, int n, int rows) {
        auto p = RAD_NULL_HANDLE;
        if (w)
            p = RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", g.eps),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(w));
        else
            p = RAD_OP(b, "rmsnorm",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", g.eps),
                                  RAD_STR("dtype", g.dtype)),
                       RAD_NOWEIGHTS);
        return OpWeight{p, w};
    };
    auto mix = [&](rad_weight w, int row) {
        return OpWeight{RAD_OP(b, "inkling_mix",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_INT("query", row), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w)),
                        w};
    };
    auto dense = [&](const char* name, int n, int k, int l) {
        rad_weight w = weight(name, RAD_BF16, {n, k}, l);
        return OpWeight{RAD_OP(b, "gemm_nt",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", n), RAD_INT("K", k),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(w)),
                        w};
    };
    m.x = buf("hidden", E);
    m.prelude = buf("prelude", E);
    m.prev_block = buf("previous_block", E);
    m.prev_out = buf("previous_output", E);
    for (int j = 0; j < 4; ++j)
        m.block_out[j] = buf(nm.f("block.%d", j), E);
    for (int j = 0; j < 4; ++j) {
        m.message[j] = buf(nm.f("message.%d", j), E);
        m.pair[j] = buf(nm.f("controller_input.%d", j), 2 * E);
        m.low[j] = buf(nm.f("controller_low.%d", j), m.rank);
        m.ctl[j] = buf(nm.f("controller_pair_low.%d", j), 2 * E + m.rank);
        m.gain[j] = buf(nm.f("controller_gain.%d", j), E);
        m.forget[j] = buf(nm.f("controller_forget.%d", j), E);
    }
    auto activation = [&](ActFP8& a, QuantFP8& q, const char* id, int width) {
        a.x = buf(id, width);
        RAD_ARCH_TRY(a.declare_qs(b, nm, g, id, width));
        RAD_ARCH_TRY(rad_buf_concurrent(b, a.q));
        RAD_ARCH_TRY(rad_buf_concurrent(b, a.s));
        return q.declare(b, g, a, width);
    };
    for (int j = 0; j < 3; ++j) {
        m.mixed[j] = buf(nm.f("mixed.%d", j), E);
        RAD_ARCH_TRY(activation(m.act[j], m.quant[j], nm.f("input.%d", j), E));
    }
    RAD_ARCH_TRY(activation(m.heads, m.head_quant, "attention_value", Q));
    m.q = buf("q", Q);
    m.k = buf("k", K);
    m.v = buf("v", K);
    m.r = buf("relative", R);
    m.sink = buf("sink", H);
    m.gate = buf("attention_gate", Q);
    for (int j = 0; j < 2; ++j)
        m.dyn[j] = buf(nm.f("dynamic_taps.%d", j), 4 * g.n_head_kv);
    m.kout = buf("convolved_k", K);
    m.vout = buf("convolved_v", K);
    m.conv_input = buf("attention_out", E);
    m.delta = buf("delta", E);
    m.mlp_input = buf("mlp_input", E);
    m.gathered = buf("output_hidden", E, O);
    m.logits = buf("logits", g.n_vocab, O, RAD_F32);
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    // Checkpoint edge matrices are padded. The sampler operates on the
    // tokenizer's vocabulary; the loader also verifies the embedding span.
    auto edge = [&](const char* name) {
        map_rows(b, name, {{name, 0, g.n_vocab}});
        return decl_w(b, name, RAD_BF16, {g.n_vocab, E}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW,
                      grp_model());
    };
    auto ew = edge("model.llm.embed.weight");
    m.embed = {RAD_OP(b, "embed_lookup",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                 RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(ew)),
               ew};
    m.embnorm = norm(weight("model.llm.embed_norm.weight", RAD_BF16, {E}, -1), E, T);
    m.unit = norm(0, E, T).op;
    m.cross[0] = weight("model.llm.middle_cycle_cross_pass_queries", RAD_F32,
                        {2 * (m.end - m.start), E}, -1);
    m.cross[1] = weight("model.llm.middle_cycle_cross_pass_kv_queries", RAD_F32,
                        {2 * (m.end - m.start), E}, -1);
    m.copy = RAD_OP(b, "cast",
                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("from", "bf16"),
                               RAD_STR("to", "bf16")),
                    RAD_NOWEIGHTS);
    m.add = RAD_OP(b, "add",
                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                   RAD_NOWEIGHTS);
    m.control = RAD_OP(b, "inkling_control",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
    m.sigmoid = RAD_OP(b, "sigmoid",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
    m.mul = RAD_OP(b, "mul",
                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q), RAD_STR("dtype", "bf16")),
                   RAD_NOWEIGHTS);
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = RAD_BF16;
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim = g.head_dim;
    m.full = rad_decl_kv_group(b, "global_kv", &kd);
    kd.kind = RAD_KV_WINDOW;
    kd.window = W;
    m.window = rad_decl_kv_group(b, "local_kv", &kd);
    for (int j = 0; j < 4; ++j) {
        RadKVGroupDecl cd{};
        cd.kind = RAD_KV_CONV;
        cd.dtype = RAD_BF16;
        cd.n_head_kv = 1;
        cd.head_dim = j < 2 ? K : E;
        cd.conv_width = 4;
        m.history[j] = rad_decl_kv_group(b, nm.f("conv.%d", j), &cd);
    }
    auto& mw = m.mw;
    const int top = meta->n_expert_used, ne = meta->n_expert;
    const int batch_rows = std::min(256, T);
    mw.x = m.mlp_input;
    mw.h = m.act[0];
    mw.logits = buf("router_logits", ne, T, RAD_F32);
    mw.ids = buf("routes", top, T, RAD_I32);
    mw.ew = buf("route_weights", top, T, RAD_F32);
    mw.eoff = decl_b(b, "expert_offsets", RAD_I32, {ne + 1}, RAD_BUF_PERSIST);
    mw.ecnt = decl_b(b, "expert_counts", RAD_I32, {ne}, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, "sorted_routes", RAD_I32, {batch_rows * top}, RAD_BUF_PERSIST);
    mw.egu = buf("expert_gate_up", 2 * F, batch_rows * top);
    mw.eff.x = buf("expert_activation", F, batch_rows * top);
    RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "expert_activation", F, batch_rows * top));
    RAD_ARCH_TRY(rad_buf_concurrent(b, mw.eff.q));
    RAD_ARCH_TRY(rad_buf_concurrent(b, mw.eff.s));
    mw.edn = buf("expert_output", E, batch_rows * top);
    m.layers.resize(g.n_layer);
    for (int l = 0; l < g.n_layer; ++l) {
        Layer& a = m.layers[l];
        a.local = local[l];
        a.kv = a.local ? m.window : m.full;
        auto src = [&](const char* s) { return nm.ckpt("model.llm.layers.%d.%s", l, s); };
        auto w = [&](const char* s, uint32_t dt, std::initializer_list<int64_t> dims) {
            return weight(src(s), dt, dims, l);
        };
        auto linear = [&](LinearFP8& lin, const char* s, int n, int k, const ActFP8& in,
                          rad_buf out) {
            return lin.declare(b, nm, g, src(s), n, k, RAD_SHARD_NONE, grp_layer(l),
                               {nm.ckpt("%s.weight", src(s))}, in, out);
        };
        if (l > 0) {
            auto name = nm.ckpt("model.llm.attn_res.attn_queries.%d", l - 1);
            auto query = a.local ? weight(name, RAD_F32, {E}, l) : weight(name, RAD_F32, {3, E}, l);
            for (int j = 0; j < 3; ++j)
                a.mix[j] = mix(query, a.local ? 0 : j);
        }
        const char* norms[] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
        for (int j = 0; j < 3; ++j)
            a.norm[j] = a.local && j
                            ? a.norm[0]
                            : norm(w(a.local ? "attn_norm.weight" : norms[j], RAD_BF16, {E}), E, T);
        // The input norm and its quantiser share a launch; the BF16 row stays
        // available to the sink and dynamic-tap projections.
        for (int j = 0; j < 3; ++j)
            RAD_ARCH_TRY(a.prep[j].declare(b, g, a.norm[j].w, m.mixed[j], m.act[j], E));
        const bool fronts = l > 0 && rad_op_declared(b, "inkling_front");
        if (fronts) {
            a.front[0] = RAD_OP(b, "inkling_front",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                           RAD_INT("query0", 0), RAD_F64("eps", g.eps),
                                           RAD_F64("wadd", g.wadd), RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(a.mix[0].w, a.norm[0].w));
            a.front[1] = RAD_OP(b, "inkling_front",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                           RAD_INT("query0", a.local ? 0 : 1),
                                           RAD_INT("query1", a.local ? 0 : 2),
                                           RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                           RAD_INT("group", RAD_FP8_BLOCK),
                                           RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(a.mix[1].w, a.norm[1].w, a.mix[2].w, a.norm[2].w));
        }
        if (l >= m.start && l < m.end) {
            const char* sites[] = {"attn", "k", "v", "mlp"};
            for (int j = 0; j < 4; ++j) {
                a.msg[j] = mix(m.cross[j == 1 || j == 2], 2 * (l - m.start) + (j >= 2));
                auto ctrl = [&](const char* s, int n, int k) {
                    return dense(src(nm.ckpt("controllers.%s.%s_weight", sites[j], s)), n, k, l);
                };
                a.ctrl[j] = {ctrl("down", m.rank, 2 * E), ctrl("gain", E, m.rank),
                             ctrl("forget", E, m.rank)};
            }
            if (fronts && m.rank == 64) {
                const int row = 2 * (l - m.start);
                a.front_fb[0] =
                    RAD_OP(b, "inkling_front",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("query0", 0),
                                      RAD_INT("mquery0", row), RAD_INT("rank", m.rank),
                                      RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                      RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(a.mix[0].w, a.msg[0].w, a.ctrl[0].down.w, a.ctrl[0].gain.w,
                                       a.ctrl[0].forget.w, a.norm[0].w));
                a.front_fb[1] =
                    RAD_OP(b, "inkling_front",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                      RAD_INT("query0", a.local ? 0 : 1),
                                      RAD_INT("query1", a.local ? 0 : 2), RAD_INT("mquery0", row),
                                      RAD_INT("mquery1", row + 1), RAD_INT("rank", m.rank),
                                      RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                      RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(a.mix[1].w, a.msg[1].w, a.ctrl[1].down.w, a.ctrl[1].gain.w,
                                       a.ctrl[1].forget.w, a.norm[1].w, a.mix[2].w, a.msg[2].w,
                                       a.ctrl[2].down.w, a.ctrl[2].gain.w, a.ctrl[2].forget.w,
                                       a.norm[2].w));
                for (int st = 0; st < 4; ++st) {
                    a.front_stage[0][st] =
                        RAD_OP(b, "inkling_front",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("query0", 0),
                                          RAD_INT("mquery0", row), RAD_INT("rank", m.rank),
                                          RAD_INT("stage", st + 1), RAD_F64("eps", g.eps),
                                          RAD_F64("wadd", g.wadd), RAD_INT("group", RAD_FP8_BLOCK),
                                          RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(a.mix[0].w, a.msg[0].w, a.ctrl[0].down.w,
                                           a.ctrl[0].gain.w, a.ctrl[0].forget.w, a.norm[0].w));
                    a.front_stage[1][st] =
                        RAD_OP(b, "inkling_front",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                          RAD_INT("query0", a.local ? 0 : 1),
                                          RAD_INT("query1", a.local ? 0 : 2),
                                          RAD_INT("mquery0", row), RAD_INT("mquery1", row + 1),
                                          RAD_INT("rank", m.rank), RAD_INT("stage", st + 1),
                                          RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                          RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                               RAD_WEIGHTS(a.mix[1].w, a.msg[1].w, a.ctrl[1].down.w,
                                           a.ctrl[1].gain.w, a.ctrl[1].forget.w, a.norm[1].w,
                                           a.mix[2].w, a.msg[2].w, a.ctrl[2].down.w,
                                           a.ctrl[2].gain.w, a.ctrl[2].forget.w, a.norm[2].w));
                }
            }
        }
        RAD_ARCH_TRY(linear(a.q, "attn.wq_du", Q, E, m.act[0], m.q));
        RAD_ARCH_TRY(linear(a.k, "attn.wk_dv", K, E, m.act[1], m.k));
        RAD_ARCH_TRY(linear(a.v, "attn.wv_dv", K, E, m.act[2], m.v));
        RAD_ARCH_TRY(linear(a.rel, "attn.wr_du", R, E, m.act[0], m.r));
        RAD_ARCH_TRY(linear(a.gate, "attn.gate_attn", Q, E, m.act[0], m.gate));
        RAD_ARCH_TRY(linear(a.out, "attn.wo_ud", E, Q, m.heads, m.conv_input));
        a.sink = dense(src("attn.attn_sink_proj.weight"), H, E, l);
        const char* sites[] = {"attn.k_sconv", "attn.v_sconv", "attn_sconv", "mlp_sconv"};
        for (int j = 0; j < 4; ++j) {
            int n = j < 2 ? K : E;
            bool dynamic = j < 2 && !a.local;
            if (dynamic)
                a.dynamic[j] =
                    dense(src(nm.ckpt("%s.weight_proj", sites[j])), 4 * g.n_head_kv, E, l);
            auto taps = dynamic ? w(nm.ckpt("%s.static_w", sites[j]), RAD_BF16, {4, n})
                                : w(nm.ckpt("%s.weight", sites[j]), RAD_BF16, {n, 1, 4});
            a.conv[j] = {RAD_OP(b, "inkling_conv",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", n),
                                           RAD_INT("dim", g.head_dim), RAD_STR("dtype", g.dtype)),
                                RAD_WEIGHTS(taps)),
                         taps};
        }
        a.qscale = w("attn.q_l2_clip.scale", RAD_BF16, {H, g.head_dim});
        a.rscale = w("attn.rel_l2_clip.scale", RAD_BF16, {H, m.rel_dim});
        auto clip = [&](int n, int d, double cap, rad_weight gain, bool tau) {
            const RadParam params[] = {
                RAD_RANGE("M", 1, T),
                RAD_INT("n", n),
                RAD_INT("dim", d),
                RAD_F64("cap", cap),
                RAD_F64("alpha", tau && !a.local ? cf("log_scaling_alpha") : 0),
                RAD_F64("floor", ci("log_scaling_n_floor")),
                RAD_STR("dtype", g.dtype)};
            return rad_decl_op(b, "inkling_clip", params, 7, gain ? &gain : nullptr, gain ? 1 : 0);
        };
        a.qclip = clip(Q, g.head_dim, cf("qk_l2_clip_threshold"), a.qscale, true);
        a.kclip = clip(K, g.head_dim, cf("qk_l2_clip_threshold"), 0, false);
        a.rclip = clip(R, m.rel_dim, cf("rel_l2_clip_threshold"), a.rscale, true);
        // The query's and the relative term's clips share the position scaling, and a launch.
        a.qrclip = RAD_OP(b, "inkling_clip",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q), RAD_INT("dim", g.head_dim),
                                     RAD_F64("cap", cf("qk_l2_clip_threshold")),
                                     RAD_F64("alpha", a.local ? 0 : cf("log_scaling_alpha")),
                                     RAD_F64("floor", ci("log_scaling_n_floor")),
                                     RAD_INT("n2", R), RAD_INT("dim2", m.rel_dim),
                                     RAD_F64("cap2", cf("rel_l2_clip_threshold")),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(a.qscale, a.rscale));
        a.vnorm = norm(0, g.head_dim, T * g.n_head_kv).op;
        // The key's clip, the value's head norm and the store as one launch.
        if (rad_op_declared(b, "inkling_kv_finish") && g.head_dim <= 128)
            a.kvfin = RAD_OP(b, "inkling_kv_finish",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", K), RAD_INT("dim", g.head_dim),
                                        RAD_F64("cap", cf("qk_l2_clip_threshold")),
                                        RAD_F64("eps", g.eps), RAD_INT("block_size", RAD_KV_BLOCK),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS);
        a.bias = w("attn.rel_logits_proj.proj", RAD_BF16, {m.rel_dim, extent});
        a.attention =
            RAD_OP(b, "inkling_attention",
                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", Q), RAD_INT("heads", H),
                              RAD_INT("rel", m.rel_dim), RAD_INT("extent", extent),
                              RAD_INT("window", a.local ? W : 0),
                              RAD_INT("block_size", RAD_KV_BLOCK), RAD_STR("dtype", g.dtype)),
                   RAD_WEIGHTS(a.bias));
        a.store =
            RAD_OP(b, "kv_store",
                   RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                              RAD_INT("n_head_kv", g.n_head_kv),
                              RAD_INT("block_size", RAD_KV_BLOCK), RAD_STR("kv_dtype", "bf16")),
                   RAD_NOWEIGHTS);
        a.ffmix = mix(weight(nm.ckpt("model.llm.attn_res.mlp_queries.%d", l), RAD_F32, {E}, l), 0);
        MoeFP8::Src ms{};
        auto& mc = ms.cfg;
        mc.n_expert = mc.n_expert_all = ne;
        mc.top_k = top;
        mc.sigmoid_router = 1;
        mc.n_ff_exp = F;
        mc.rows = batch_rows;
        mc.route_scale = cf("route_scale");
        mc.norm_topk = 1;
        mc.situ_gate_cap = cf("mlp_gate_softcap");
        mc.situ_up_cap = cf("mlp_up_softcap");
        ms.norm = src("mlp_norm.weight");
        ms.router = src("mlp.gate.weight");
        ms.router_bias = src("mlp.gate.bias");
        ms.experts_gate_up = src("mlp.experts.w13_weight");
        ms.experts_down = src("mlp.experts.w2_weight");
        RAD_ARCH_TRY(MoeFP8::probe(b, nm, l, ms, &mc));
        RAD_ARCH_TRY(a.moe.declare(b, nm, g, l, mw, ms, false, false));
        // The MLP's input site as one inkling_front: the mixture (and, on a feedback visit, its
        // controller), then the block's own input norm and quantiser.
        if (rad_op_declared(b, "inkling_front") && a.moe.w_norm && !a.moe.ext_in) {
            a.front_mlp = RAD_OP(b, "inkling_front",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("query0", 0),
                                            RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                            RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", g.dtype)),
                                 RAD_WEIGHTS(a.ffmix.w, a.moe.w_norm));
            if (l >= m.start && l < m.end && m.rank == 64)
                a.front_mlp_fb =
                    RAD_OP(b, "inkling_front",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("query0", 0),
                                      RAD_INT("mquery0", 2 * (l - m.start) + 1),
                                      RAD_INT("rank", m.rank), RAD_F64("eps", g.eps),
                                      RAD_F64("wadd", g.wadd), RAD_INT("group", RAD_FP8_BLOCK),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_WEIGHTS(a.ffmix.w, a.msg[3].w, a.ctrl[3].down.w, a.ctrl[3].gain.w,
                                       a.ctrl[3].forget.w, a.moe.w_norm));
        }
    }
    int virt = 0;
    auto bind = [&](int l) {
        RAD_ARCH_TRY(rad_bind_layer_kv(b, virt, m.layers[l].kv));
        for (auto h : m.history)
            RAD_ARCH_TRY(rad_bind_layer_kv(b, virt, h));
        ++virt;
        return int(RAD_OK);
    };
    for (int l = 0; l < m.start; ++l)
        RAD_ARCH_TRY(bind(l));
    for (int p = 0; p < m.passes; ++p)
        for (int l = m.start; l < m.end; ++l)
            RAD_ARCH_TRY(bind(l));
    for (int l = m.end; l < g.n_layer; ++l)
        RAD_ARCH_TRY(bind(l));
    m.finalmix = mix(weight("model.llm.attn_res.output_query", RAD_F32, {E}, -1), 0);
    m.finalnorm = norm(weight("model.llm.norm.weight", RAD_BF16, {E}, -1), E, m.drafting ? T : O);
    /* The output table is read whole twice a step (the draft's base scores, then the target's
     * rows), so a recipe may store it as 8-bit codes; logits_gemm takes the kernel the stored
     * codes name. */
    const char* hname = "model.llm.unembed.weight";
    if (rad_meta_geti(meta, "radiance.head_int4", 0)) {
        /* Container meta radiance.head_int4 = 1: the output table is block-scaled int4
         * (NAME.i4 packed nibbles, NAME.i4e an exponent a 32 of K) and the scores run on
         * gemm_int4, the final hidden state packed to int4 too. The stored 8-bit or bf16 table
         * is not declared, so it is not loaded; the drafter's base scores read the same table. */
        auto plane = [&](const char* name, uint32_t dt, int width) {
            map_copy(b, name, name);
            return decl_w(b, name, dt, {g.n_vocab, width}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_model());
        };
        auto we = plane("model.llm.unembed.weight.i4e", RAD_I8, E / 32);
        auto w4 = plane("model.llm.unembed.weight.i4", RAD_U8, E / 2);
        m.head = {RAD_OP(b, "gemm_int4",
                         RAD_PARAMS(RAD_RANGE("M", 1, std::max(O, 1)), RAD_INT("N", g.n_vocab),
                                    RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(w4, we)),
                  w4, we};
    } else {
        map_rows(b, hname, {{hname, 0, g.n_vocab}});
        auto hw = decl_w(b, hname, weight_codes_dtype(b, hname, RAD_BF16), {g.n_vocab, E},
                         RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
        m.head = {RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, O), RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", E), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(hw)),
                  hw};
    }
    m.gather = RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, O), RAD_INT("n", E), RAD_STR("dtype", g.dtype)),
                      RAD_NOWEIGHTS);
    m.cap =
        RAD_OP(b, "logit_softcap",
               RAD_PARAMS(RAD_RANGE("M", 1, O), RAD_INT("n", g.n_vocab),
                          RAD_F64("cap", cf("final_logit_softcapping")), RAD_STR("dtype", "f32")),
               RAD_NOWEIGHTS);
    if (ctx->max_enc_patches > 0) {
        RAD_ARCH_TRY(m.media_rows.declare(b, T, E, m.x));
        RAD_ARCH_TRY(m.vision.declare(b, nm, meta, ctx, E));
    }
    if (use_df2) {
        RAD_ARCH_TRY(m.df2.declare(b, meta, ctx, m));
        m.draft.parents = m.df2.parents;   // the trunk's tree operands read the proposer's parents
        return RAD_OK;
    }
    if (m.drafting)
        return m.draft.declare(b, meta, ctx, m);
    return RAD_OK;
}

struct Decoder {
    Model& m;
    RadCtx* c;
    const RadBatch* batch;
    const int T;
    Bank blocks;
    int visit = 0;
    RadOperand rows(rad_buf h) const { return brows(h, T); }
    void copy(rad_buf from, rad_buf to) const { RAD_ISSUE(c, m.copy, rows(from), rows(to)); }
    void weighted(OpWeight op, rad_buf from, rad_buf to) const {
        RAD_ISSUE(c, op.op, rows(from), RAD_W(op.w), rows(to));
    }
    void mix(OpWeight op, const Bank& states, rad_buf current, rad_buf out) const {
        RadOperand inputs[7] = {rows(current), RAD_NONE,    RAD_NONE, RAD_NONE,
                                RAD_NONE,      RAD_W(op.w), rows(out)};
        for (size_t i = 0; i < states.size(); ++i)
            inputs[1 + i] = rows(states[i]);
        rad_issue(c, op.op, inputs, 7, T);
    }
    // A site's message controller in the stages the card can overlap across sites: each stage
    // of one site depends only on that site's earlier stages and buffers.
    void control_units(int j, rad_buf in) const {
        const int E = m.g.n_embd;
        RAD_ISSUE(c, m.unit, rows(in), RAD_NONE, bcol(m.pair[j], 0, E, T));
    }
    void control_message(int j) const {
        const int E = m.g.n_embd;
        RAD_ISSUE(c, m.unit, rows(m.message[j]), RAD_NONE, bcol(m.pair[j], E, E, T));
    }
    void control_down(const Layer& a, int j) const { weighted(a.ctrl[j].down, m.pair[j], m.low[j]); }
    void control_gates(const Layer& a, int j) const {
        weighted(a.ctrl[j].gain, m.low[j], m.gain[j]);
        weighted(a.ctrl[j].forget, m.low[j], m.forget[j]);
    }
    void control_apply(int j, rad_buf in) const {
        RAD_ISSUE(c, m.control, rows(in), rows(m.message[j]), rows(m.gain[j]), rows(m.forget[j]),
                  rows(in));
    }
    void dynamic_taps(const Layer& a, int site) const {
        if (site < 2 && !a.local)
            weighted(a.dynamic[site], m.act[site + 1].x, m.dyn[site]);
    }
    // With `res`, out = res + the convolution: the residual add in the convolution's launch.
    void conv(const Layer& a, int site, rad_buf in, rad_buf out, rad_buf res = 0) const {
        const bool dynamic = site < 2 && !a.local;
        auto group = m.history[site];
        auto* hist = kv_batch(batch, group);
        int pitch = hist->state_index_pitch ? hist->state_index_pitch : 1;
        RAD_ISSUE(c, a.conv[site].op, rows(in), RAD_W(a.conv[site].w),
                  dynamic ? rows(m.dyn[site]) : RAD_NONE, kv_cache(group, visit),
                  praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                  praw2(hist->state_index, RAD_I32, batch->n_seq, pitch),
                  praw(batch->ctx_lens, RAD_I32, batch->n_seq), rows(out),
                  m.drafting && batch->phase == RAD_PHASE_DECODE
                      ? praw(batch->num_accepted, RAD_I32, batch->n_seq)
                      : RAD_NONE,
                  m.draft.parents && batch->phase == RAD_PHASE_DECODE && batch->spec_parent
                      ? praw(batch->spec_parent, RAD_I32, T) : RAD_NONE,
                  m.draft.parents && batch->phase == RAD_PHASE_DECODE && batch->spec_path
                      ? praw2(batch->spec_path, RAD_I32, batch->n_seq, batch->spec_path_w) : RAD_NONE,
                  res ? rows(res) : RAD_NONE);
    }
    void layer(int l, bool feedback) {
        if (m.drafting) {
            const int t = visit == 5 ? 0 : visit == 23 ? 1 : visit == 41 ? 2 : -1;
            if (t >= 0 && m.df2.on)
                m.df2.tap(c, m.x, T, t);
            else if (t >= 0)
                copy(m.x, m.draft.taps[t]);
        }
        Layer& a = m.layers[l];
        Bank prior;
        if (feedback)
            prior.push_back(m.prev_block);
        // Local layers share the depth query and input norm across Q, K and V.
        // A feedback visit still has three distinct message controllers.
        const bool shared = a.local && !feedback;
        // Two lanes: the key and value path runs on the second lane beside the query path. The
        // card takes launches from two queues at once, and until the attention the two paths
        // share only what they read. Within a lane the sites' controller stages are issued a
        // stage across the sites, so the launches of a stage overlap.
        //
        // A pass of up to 16 rows takes one lane instead. Its launches are chained, so the
        // independent ones already run together on one queue, and a lane join is two packets
        // the packet processor has to notice: 5 us each at best, and in runs where the processor
        // was slow to notice (about 40 us a join, most runs with the MLP site fused) 23.3 ms a
        // step against 19.5. RADIANCE_INKLING_LANES: 0 never two lanes, 2 always, else by rows.
        static const int lanes = [] {
            const char* v = getenv("RADIANCE_INKLING_LANES");
            return v && *v ? atoi(v) : 1;
        }();
        const bool two = lanes == 2 || (lanes == 1 && T > 16);
        auto lane = [&](int n) { if (two) rad_lane(c, n); };
        auto join = [&](int from, int to) { if (two) rad_lane_join(c, from, to); };
        static const bool fronts = [] {
            const char* v = getenv("RADIANCE_INKLING_FRONT");
            return !(v && *v == '0');
        }();
        auto front_issue = [&](rad_op fop, int j0, int j1) {
            {
                const int E = m.g.n_embd;
                RadOperand o[31];
                for (auto& x : o)
                    x = RAD_NONE;
                o[0] = rows(m.x);
                for (size_t i = 0; i < blocks.size(); ++i)
                    o[1 + i] = rows(blocks[i]);
                if (feedback) {
                    o[5] = rows(m.prev_out);
                    o[6] = rows(m.prev_block);
                }
                for (int j = j0; j < j1; ++j) {
                    RadOperand* s = o + 7 + 12 * (j - j0);
                    s[0] = RAD_W(a.mix[j].w);
                    s[1] = rows(m.mixed[j]);
                    if (feedback) {
                        s[2] = RAD_W(a.msg[j].w);
                        s[3] = RAD_W(a.ctrl[j].down.w);
                        s[4] = RAD_W(a.ctrl[j].gain.w);
                        s[5] = RAD_W(a.ctrl[j].forget.w);
                        s[6] = rows(m.message[j]);
                        s[7] = rows(m.ctl[j]);
                    }
                    s[8] = RAD_W(a.norm[j].w);
                    s[9] = rows(m.act[j].x);
                    s[10] = brow_slice(m.act[j].q, 0, T, E);
                    s[11] = brow_slice(m.act[j].s, 0, T, E / RAD_FP8_BLOCK);
                }
                // Every operand the schema lists, absent ones as none: an op issued with fewer is
                // not bounded by the overlap analysis and is ordered against its neighbours.
                rad_issue(c, fop, o, 31, T);
            }
        };
        auto inputs = [&](int j0, int j1) {
            // One op for the sites asked for: the query site, or the key and value sites. The
            // controller's projections are one row tile there, so a longer pass takes the run.
            const rad_op fop = !fronts || j1 - j0 > 2 || (j0 && j1 - j0 != 2) ? 0
                               : feedback ? (T <= 16 ? a.front_fb[j0 != 0] : 0) : a.front[j0 != 0];
            if (fop) {
                front_issue(fop, j0, j1);
                return;
            }
            for (int j = j0; j < j1; ++j) {
                if (l)
                    mix(a.mix[j], blocks, m.x, m.mixed[j]);
                else
                    copy(m.x, m.mixed[j]);
            }
            if (feedback) {
                for (int j = j0; j < j1; ++j)
                    mix(a.msg[j], prior, m.prev_out, m.message[j]);
                for (int j = j0; j < j1; ++j)
                    control_units(j, m.mixed[j]);
                for (int j = j0; j < j1; ++j)
                    control_message(j);
                for (int j = j0; j < j1; ++j)
                    control_down(a, j);
                for (int j = j0; j < j1; ++j)
                    control_gates(a, j);
                for (int j = j0; j < j1; ++j)
                    control_apply(j, m.mixed[j]);
            }
            for (int j = j0; j < j1; ++j)
                a.prep[j].step(c, T);
        };
        // The launches a visit shares between neighbours (bits: 1 the paired clip, 2 the
        // attention's gate and quantiser, 4 the residual in the convolution, 8 the MLP site,
        // 16 the key and value path's clip, norm and store, 32 the controllers a stage across
        // the attention's sites).
        static const int fuse = [] {
            const char* v = getenv("RADIANCE_INKLING_FUSE");
            return v && *v ? atoi(v) : 63;
        }();
        const rad_op mlp_front = !(fuse & 8) || !fronts ? 0
                                 : feedback ? (T <= 16 ? a.front_mlp_fb : 0) : a.front_mlp;
        auto pos = praw(batch->positions, RAD_I32, T);
        auto* kv = kv_batch(batch, a.kv);
        // Lane 1 starts behind the residual lane 0 last wrote (and, for a shared input, its norm).
        const bool gated = (fuse & 2) != 0;
        auto kv_finish = [&] {
            if (a.kvfin && (fuse & 16)) {
                RAD_ISSUE(c, a.kvfin, rows(m.kout), rows(m.vout),
                          praw(kv->slot_mapping, RAD_I32, T), kv_cache(a.kv, visit));
                return;
            }
            RAD_ISSUE(c, a.kclip, rows(m.kout), RAD_NONE, pos, RAD_NONE, RAD_NONE);
            RAD_ISSUE_N(c, a.vnorm, T * m.g.n_head_kv, rows(m.vout), RAD_NONE, rows(m.vout));
            RAD_ISSUE(c, a.store, rows(m.kout), rows(m.vout), praw(kv->slot_mapping, RAD_I32, T),
                      kv_cache(a.kv, visit));
        };
        if (two) {
            if (shared)
                inputs(0, 1);
            join(0, 1);
            lane(1);
            if (!shared)
                inputs(1, 3);
            a.k.step(c, m.act[shared ? 0 : 1], m.k, T);
            a.v.step(c, m.act[shared ? 0 : 2], m.v, T);
            dynamic_taps(a, 0);
            dynamic_taps(a, 1);
            conv(a, 0, m.k, m.kout);
            conv(a, 1, m.v, m.vout);
            kv_finish();
            lane(0);
            if (!shared)
                inputs(0, 1);
            a.q.step(c, m.act[0], m.q, T);
            a.rel.step(c, m.act[0], m.r, T);
            a.gate.step(c, m.act[0], m.gate, T);
            weighted(a.sink, m.act[0].x, m.sink);
            if (fuse & 1)
                RAD_ISSUE(c, a.qrclip, rows(m.q), RAD_W(a.qscale), pos, rows(m.r), RAD_W(a.rscale));
            else {
                RAD_ISSUE(c, a.qclip, rows(m.q), RAD_W(a.qscale), pos, RAD_NONE, RAD_NONE);
                RAD_ISSUE(c, a.rclip, rows(m.r), RAD_W(a.rscale), pos, RAD_NONE, RAD_NONE);
            }
            if (!gated)
                RAD_ISSUE(c, m.sigmoid, rows(m.gate), rows(m.gate));
            // The MLP site's message depends only on the previous pass.
            if (feedback && !mlp_front) {
                mix(a.msg[3], prior, m.prev_out, m.message[3]);
                control_message(3);
            }
            join(1, 0);
        } else {
            // One lane. The order keeps what can run together adjacent: a launch waits only for
            // the launches it has to when it touches nothing issued since the last one that
            // waited for everything (Ctx::haz_mark), and at most six in a row may.
            if (feedback && fronts && (fuse & 32) && a.front_stage[1][3]) {
                // The controller's four launches a stage across the query site and the key and
                // value sites: a stage's two launches run together.
                for (int st = 0; st < 4; ++st) {
                    front_issue(a.front_stage[0][st], 0, 1);
                    front_issue(a.front_stage[1][st], 1, 3);
                }
            } else {
                inputs(0, 1);
                if (!shared)
                    inputs(1, 3);
            }
            a.k.step(c, m.act[shared ? 0 : 1], m.k, T);
            a.v.step(c, m.act[shared ? 0 : 2], m.v, T);
            dynamic_taps(a, 0);
            dynamic_taps(a, 1);
            a.q.step(c, m.act[0], m.q, T);
            a.rel.step(c, m.act[0], m.r, T);
            a.gate.step(c, m.act[0], m.gate, T);
            weighted(a.sink, m.act[0].x, m.sink);
            conv(a, 0, m.k, m.kout);
            conv(a, 1, m.v, m.vout);
            if (fuse & 1)
                RAD_ISSUE(c, a.qrclip, rows(m.q), RAD_W(a.qscale), pos, rows(m.r), RAD_W(a.rscale));
            else {
                RAD_ISSUE(c, a.qclip, rows(m.q), RAD_W(a.qscale), pos, RAD_NONE, RAD_NONE);
                RAD_ISSUE(c, a.rclip, rows(m.r), RAD_W(a.rscale), pos, RAD_NONE, RAD_NONE);
            }
            if (!gated)
                RAD_ISSUE(c, m.sigmoid, rows(m.gate), rows(m.gate));
            if (feedback && !mlp_front) {
                mix(a.msg[3], prior, m.prev_out, m.message[3]);
                control_message(3);
            }
            kv_finish();
        }
        RAD_ISSUE(c, a.attention, rows(m.q), rows(m.r), rows(m.sink), RAD_W(a.bias),
                  kv_cache(a.kv, visit),
                  praw2(kv->block_table, RAD_I32, batch->n_seq, kv->block_table_pitch),
                  praw(kv->seqused, RAD_I32, batch->n_seq),
                  praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), rows(m.heads.x),
                  m.draft.parents && batch->phase == RAD_PHASE_DECODE && batch->spec_parent
                      ? praw(batch->spec_parent, RAD_I32, T) : RAD_NONE,
                  gated ? rows(m.gate) : RAD_NONE,
                  gated ? brow_slice(m.heads.q, 0, T, m.g.q_dim()) : RAD_NONE,
                  gated ? brow_slice(m.heads.s, 0, T, m.g.q_dim() / RAD_FP8_BLOCK) : RAD_NONE);
        if (!gated) {
            RAD_ISSUE(c, m.mul, rows(m.heads.x), rows(m.gate), rows(m.heads.x));
            m.head_quant.step(c, T);
        }
        a.out.step(c, m.heads, m.conv_input, T);
        const bool block_start = l % m.block == 0, folded = (fuse & 4) != 0;
        if (folded && !block_start)
            conv(a, 2, m.conv_input, m.x, m.x);
        else
            conv(a, 2, m.conv_input, m.delta);
        if (folded && !block_start) {
        } else if (block_start) {
            rad_buf saved = m.block_out[blocks.size()];
            copy(m.x, saved);
            blocks.push_back(saved);
            copy(m.delta, m.x);
        } else
            RAD_ISSUE(c, m.add, rows(m.x), rows(m.delta), rows(m.x));
        if (mlp_front) {
            const int E = m.g.n_embd;
            RadOperand o[31];
            for (auto& x : o)
                x = RAD_NONE;
            o[0] = rows(m.x);
            for (size_t i = 0; i < blocks.size(); ++i)
                o[1 + i] = rows(blocks[i]);
            o[7] = RAD_W(a.ffmix.w);
            o[8] = rows(m.mlp_input);
            if (feedback) {
                o[5] = rows(m.prev_out);
                o[6] = rows(m.prev_block);
                o[9] = RAD_W(a.msg[3].w);
                o[10] = RAD_W(a.ctrl[3].down.w);
                o[11] = RAD_W(a.ctrl[3].gain.w);
                o[12] = RAD_W(a.ctrl[3].forget.w);
                o[13] = rows(m.message[3]);
                o[14] = rows(m.ctl[3]);
            }
            o[15] = RAD_W(a.moe.w_norm);
            o[16] = rows(m.mw.h.x);
            o[17] = brow_slice(m.mw.h.q, 0, T, E);
            o[18] = brow_slice(m.mw.h.s, 0, T, E / RAD_FP8_BLOCK);
            rad_issue(c, mlp_front, o, 31, T);
        } else {
            mix(a.ffmix, blocks, m.x, m.mlp_input);
            if (feedback) {
                control_units(3, m.mlp_input);
                control_down(a, 3);
                control_gates(a, 3);
                control_apply(3, m.mlp_input);
            }
        }
        a.moe.step(c, batch, mlp_front != 0);
        if (folded)
            conv(a, 3, m.mw.h.x, m.x, m.x);
        else {
            conv(a, 3, m.mw.h.x, m.delta);
            RAD_ISSUE(c, m.add, rows(m.x), rows(m.delta), rows(m.x));
        }
        ++visit;
    }
    void run() {
        RAD_ISSUE(c, m.embed.op, praw(batch->token_ids, RAD_I32, T), RAD_W(m.embed.w), rows(m.x));
        weighted(m.embnorm, m.x, m.x);
        m.media_rows.step(c, batch, m.x, T);
        for (int l = 0; l < m.start; ++l)
            layer(l, false);
        copy(m.x, m.prelude);
        auto prelude = blocks;
        for (int p = 0; p < m.passes; ++p) {
            if (p) {
                copy(blocks.back(), m.prev_block);
                copy(m.x, m.prev_out);
                blocks = prelude;
                copy(m.prelude, m.x);
            }
            for (int l = m.start; l < m.end; ++l)
                layer(l, p != 0);
        }
        for (int l = m.end; l < m.g.n_layer; ++l)
            layer(l, false);
        auto O = batch->n_out;
        if (!O && !m.drafting)
            return;
        mix(m.finalmix, blocks, m.x, m.mlp_input);
        const rad_buf fin = m.df2.on ? m.df2.fin : m.draft.taps[3];
        if (m.drafting) {
            weighted(m.finalnorm, m.mlp_input, fin);
            if (m.df2.on)
                m.df2.tap(c, fin, T, 3);
            if (!O)
                return;
        }
        RAD_ISSUE_N(c, m.gather, O, rows(m.drafting ? fin : m.mlp_input),
                    praw(batch->out_ids, RAD_I32, O), brows(m.gathered, O));
        if (!m.drafting)
            RAD_ISSUE_N(c, m.finalnorm.op, O, brows(m.gathered, O), RAD_W(m.finalnorm.w),
                        brows(m.gathered, O));
        if (m.head.w_exp)
            RAD_ISSUE_N(c, m.head.op, O, brows(m.gathered, O), RAD_W(m.head.w),
                        RAD_W(m.head.w_exp), brows(m.logits, O));
        else
            RAD_ISSUE_N(c, m.head.op, O, brows(m.gathered, O), RAD_W(m.head.w), brows(m.logits, O));
        RAD_ISSUE_N(c, m.cap, O, brows(m.logits, O), brows(m.logits, O));
    }
};
static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->enc) {
        model.vision.step(c, batch);
        return;
    }
    if (model.df2.on && batch->draft_pass) {
        if (batch->draft_pass > 0) model.df2.df.step(c, batch);
        else                       model.df2.df.context(c, batch);
        return;
    }
    if (model.drafting && batch->draft_pass) {
        model.draft.step(c, batch, model);
        return;
    }
    if ((batch->n_mm_rows && !model.media_rows.op) || batch->draft_pass ||
        (batch->spec_parent && !model.draft.parents)) {
        rad_step_fail(c, "Inkling decoder received an unsupported pass");
        return;
    }
    Decoder run{model, c, batch, (int)batch->n_tok, {}, 0};
    run.run();
}
} // namespace inkling2loop
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_CHAT_FORMAT(inkling2loop)
RAD_ARCH_PROBE(inkling2loop)
RAD_ARCH_PLUGIN(inkling2loop, "inkling2loop", "", "0.1.0",
                "Inkling 2 Mini looped multimodal decoder")
#endif
