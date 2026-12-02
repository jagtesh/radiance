// Inkling 2 with a DFlash2 drafter (arch/common/rad_block_dflash2.h): incoai's
// Inkling-2-Mini-DFlash2, merged by `rad-convert --draft-model` under `draft.` and told apart by
// draft.architectures. The block is the one Qwen3.8 serves; this wiring is what its training
// against Inkling fixes (the SGLang integration shipped with the checkpoint):
//   taps       the stream entering visits 5, 23 and 41 of the 48, and the final norm's output,
//              side by side in `src` in that order (fc's column order). The trunk already copies
//              those four for DSpark.
//   embedding  the target embeds as embed_norm(embed(id)), so the query block's rows are normed
//              after the lookup (Dflash2::op_post_embed).
//   head       the target's own 8-bit output table, read by logits_gemm (Dflash2::w_thead): no
//              draft-head copy and no rerank.
//   softcap    final_logit_softcapping applies after the selector's edge score
//              (selector_softcap_mode after_correction). A cap is increasing, so the greedy walk's
//              argmax is where it was and the chain takes none. A tree weighs the scores, so
//              dflash_tree takes the cap over the sum before its softmax (Config::tree_cap).
struct InkDflash2 {
    static constexpr int first = 48;   // the drafter's layers follow the trunk's 48 visits
    bool on = false, tree = false;
    int n_taps = 0;
    int64_t E = 0;
    rad_buf src = 0, fin = 0, parents = 0;
    rad_kvgroup kv = 0;
    Dflash2 df{};
    Dflash2::Wire w{};
    rad_op op_tap = 0;

    static bool present(const RadModelMeta* meta) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        return da && std::strstr(da, "DFlash2") &&
               std::strcmp(rad_meta_gets(meta, "radiance.inkling.drafter", ""), "dspark") != 0;
    }
    static int depth(const RadModelMeta* meta) {
        return (int)rad_meta_geti(meta, "draft.dflash_config.block_size", 0) - 1;
    }
    // Stream `t` of this step's T rows into its columns of the tap buffer.
    void tap(RadCtx* c, rad_buf s, int64_t T, int t) const {
        RAD_ISSUE_N(c, op_tap, T, brows(s, T), bcol(src, (int64_t)t * E, E, T));
    }

    template <class M>
    int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, M& m) {
        Names& nm = m.nm;
        // The drafter states the checkpoint's padded vocabulary (its codebooks' rows); it reads
        // the target's embedding and head, which hold the tokenizer's.
        Geom tg = m.g;
        tg.n_vocab_all = rad_meta_geti(meta, "draft.vocab_size", tg.n_vocab_all);
        Geom dg{};
        RAD_ARCH_TRY(drafter_geom(dg, tg, meta, "Inkling 2 DFlash2"));
        E = dg.n_embd;
        if (rad_meta_geti(meta, "draft.hidden_size", E) != E || ctx->max_seqs != 1)
            return RAD_E_UNSUPPORTED;
        if (std::strcmp(rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", ""), "5 23 41 48")) {
            fprintf(stderr, "radiance: inkling2loop: the DFlash2 drafter's target_layer_ids are '%s'; "
                            "this trunk taps 5 23 41 48\n",
                    rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", ""));
            return RAD_E_UNSUPPORTED;
        }
        if (ctx->draft_coupling) {
            fprintf(stderr, "radiance: inkling2loop: --draft-coupling is not served with the "
                            "DFlash2 drafter here\n");
            return RAD_E_UNSUPPORTED;
        }
        if (rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0) != 1.0 ||
            rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0) != 1.0) {
            fprintf(stderr, "radiance: inkling2loop: this DFlash2 checkpoint scales its embedding "
                            "or its logits; neither is applied here\n");
            return RAD_E_UNSUPPORTED;
        }
        const char* cap_mode = rad_meta_gets(meta, "draft.dflash_config.selector_softcap_mode",
                                             "before_correction");
        if (rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0) != 0.0 &&
            std::strcmp(cap_mode, "after_correction")) {
            fprintf(stderr, "radiance: inkling2loop: a DFlash2 softcap before the selector's "
                            "correction is not applied here\n");
            return RAD_E_UNSUPPORTED;
        }
        n_taps = 4;

        Dflash2::Config dc{};
        dc.short_block = 1;
        dc.n_taps = n_taps;
        const int64_t trained = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
        tree = ctx->draft_tree != 0;
        // The query block is the one the drafter was trained at, or a shorter one the deployment
        // asks for. The speculative window can be wider than the block (prompt lookup verifies up
        // to --draft-ngram-max tokens), so the block never follows it upward. A tree grows as many
        // nodes as the block drafts.
        dc.block = trained > 1 && trained <= ctx->max_spec + 1 ? trained : ctx->max_spec + 1;
        if (tree) dc.tree_nodes = dc.block - 1;
        // RADIANCE_DFLASH_TREE_NODES: a wider tree over the same block, up to the speculative
        // window (an experiment's knob; prompt lookup's check wants the block's own count).
        if (tree)
            if (const char* e = std::getenv("RADIANCE_DFLASH_TREE_NODES")) {
                const long v = std::strtol(e, nullptr, 10);
                if (v >= 1 && v <= ctx->max_spec) dc.tree_nodes = v;
            }
        dc.taps = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
        dc.group = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
        dc.sel_rank = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
        dc.sel_topk = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
        dc.causal = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
        if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
            dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                      rad_meta_geti(meta, "draft.sliding_window", 0));
        if (dc.sel_rank <= 0 || dc.sel_topk <= 0)
            return RAD_E_INVAL;
        if (dc.block < 2 || (dc.block & (dc.block - 1)) || dc.block > ctx->max_spec + 1) {
            fprintf(stderr, "radiance: inkling2loop: DFlash2's query block has to be a power of two "
                            "within the speculative window; %d draft tokens make it %lld (trained "
                            "at %lld)\n", ctx->max_spec, (long long)dc.block, (long long)trained);
            return RAD_E_UNSUPPORTED;
        }
        if (trained > 0 && trained != dc.block)
            rad_note(b, "DFlash2 was trained at block_size %lld and runs at %lld; it accepts less "
                        "away from its trained block length", (long long)trained, (long long)dc.block);

        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, first, &kv));

        const int64_t T = dg.max_tok;
        const int64_t qd = dg.n_head * dg.head_dim, kvd = dg.n_head_kv * dg.head_dim;
        int64_t qr = dg.max_seqs * dc.block;
        if (qr > T) qr = T;
        const int64_t sr = dg.max_seqs * dc.steps();
        const int64_t nodes = dc.tree_nodes > 0 ? dc.tree_nodes : dc.steps();

        // The tap buffer is written by the trunk step and read by both drafter passes; the final
        // norm's output is also the row the head gathers.
        src = decl_b(b, nm.f("df_src"), RAD_BF16, {T, (int64_t)n_taps * E}, RAD_BUF_PERSIST);
        fin = decl_b(b, nm.f("df_final"), RAD_BF16, {T, E}, RAD_BUF_PERSIST);
        if (!src || !fin) return RAD_E_INVAL;
        w.src     = src;
        w.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {T, E});
        w.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {T, kvd});
        w.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {T, kvd});
        w.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, E});
        w.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, E});
        w.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, E});
        w.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(E)});
        w.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
        w.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
        w.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
        w.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
        w.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
        w.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});
        w.srcq    = decl_b(b, nm.f("df_srcq"), RAD_F8E4M3, {T, (int64_t)n_taps * E});
        w.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, {T, fp8_blocks((int64_t)n_taps * E)});
        w.cq      = decl_b(b, nm.f("df_cq"),   RAD_F8E4M3, {T, E});
        w.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32,    {T, fp8_blocks(E)});
        w.h2q     = decl_b(b, nm.f("df_h2q"),  RAD_F8E4M3, {qr, E});
        w.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32,    {qr, fp8_blocks(E)});
        w.atq     = decl_b(b, nm.f("df_atq"),  RAD_F8E4M3, {qr, qd});
        w.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32,    {qr, fp8_blocks(qd)});
        w.ffq     = decl_b(b, nm.f("df_ffq"),  RAD_F8E4M3, {qr, dg.n_ff});
        w.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32,    {qr, fp8_blocks(dg.n_ff)});
        w.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, E});
        w.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
        // logits_gemm's f32 scores over the target's output table
        w.dlog    = decl_b(b, nm.f("df_dlog"), RAD_F32, {sr, Dflash2::thead_width(m.g.n_vocab)});
        w.cand    = decl_b(b, nm.f("df_cand"), RAD_I32, {sr, dc.sel_topk});
        w.unary   = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, dc.sel_topk});
        w.tokens  = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, nodes}, RAD_BUF_PERSIST);
        if (tree) {
            dc.tree = true;
            dc.tree_temp = 1.0;
            // --draft-tree-floor reaches declare through the environment, as for DSpark.
            if (const char* e = std::getenv("RADIANCE_DRAFT_TREE_FLOOR")) dc.tree_floor = std::strtod(e, nullptr);
            // RADIANCE_DFLASH_TREE_FLOOR: the same floor for an experiment that runs without prompt
            // lookup, where --draft-tree-floor is refused.
            if (const char* e = std::getenv("RADIANCE_DFLASH_TREE_FLOOR")) dc.tree_floor = std::strtod(e, nullptr);
            if (!(dc.tree_floor >= 0 && dc.tree_floor < 1)) return RAD_E_INVAL;
            // --draft-tree-temp, as RADIANCE_DFLASH_TREE_TEMP (the core sets it when given).
            if (const char* e = std::getenv("RADIANCE_DFLASH_TREE_TEMP")) dc.tree_temp = std::strtod(e, nullptr);
            if (!(dc.tree_temp > 0)) return RAD_E_INVAL;
            // The selector's softcap, after the correction: the tree's softmax is over the capped sum.
            dc.tree_cap = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
            w.parents = decl_b(b, nm.f("dflash_parents"), RAD_I32, {dg.max_seqs, nodes},
                               RAD_BUF_PERSIST);
            if (!w.parents) return RAD_E_INVAL;
        }
        for (rad_buf h : { w.c, w.ck, w.cv, w.x, w.h, w.h2, w.coef, w.q, w.k, w.v, w.attn, w.gate_up,
                           w.ffn, w.srcq, w.srcs, w.cq, w.cs, w.h2q, w.h2s, w.atq, w.ats, w.ffq,
                           w.ffs, w.sel_h, w.hp, w.dlog, w.cand, w.unary, w.tokens })
            if (!h) return RAD_E_INVAL;

        op_tap = RAD_OP(b, "cast",
                        RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_STR("from", "bf16"),
                                   RAD_STR("to", "bf16")),
                        RAD_NOWEIGHTS);
        // embed_norm over the query block's looked-up rows, as the trunk norms its own
        df.op_post_embed = rw(b, RAD_OP(b, "rmsnorm",
                                        RAD_PARAMS(RAD_RANGE("M", 1, qr), RAD_INT("n", E),
                                                   RAD_F64("eps", m.g.eps), RAD_STR("dtype", "bf16")),
                                        RAD_WEIGHTS(m.embnorm.w)),
                              {w.x}, {w.x});
        df.post_embed_w = m.embnorm.w;
        df.w_thead = m.head.w;
        df.thead_rows = m.g.n_vocab;
        if (!op_tap || !df.op_post_embed || !df.w_thead || m.head.w_exp) return RAD_E_INVAL;

        RAD_ARCH_TRY(df.declare(b, nm, dg, dc, first, kv, m.embed.w, "draft", nullptr, w));
        const bool tree_asked = tree;
        tree = df.cfg.tree;
        if (tree_asked && !tree) {
            fprintf(stderr, "radiance: inkling2loop: a DFlash2 tree needs dflash_tree, which no "
                            "library serves at this geometry; serve it with --draft-tree off\n");
            return RAD_E_UNSUPPORTED;
        }

        RadDrafterDecl drf{};
        drf.name = "inkling-dflash2";   // the core allows this trunk a tree beside prompt lookup
        drf.kind = RAD_DRAFT_BLOCK;
        drf.depth = (int)nodes;
        drf.block = dc.block;
        drf.proposal = w.tokens;
        drf.proposal_pitch = nodes;
        drf.window = dc.window;
        drf.mask_token = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
        if (drf.mask_token < 0 || drf.mask_token >= m.g.n_vocab) {
            fprintf(stderr, "radiance: inkling2loop: this DFlash2 checkpoint's mask_token_id (%d) "
                            "is not an id of the target's vocabulary\n", drf.mask_token);
            return RAD_E_FORMAT;
        }
        RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
        if (tree) {
            RAD_ARCH_TRY(rad_drafter_tree(b, w.parents));
            parents = w.parents;
        }
        if (df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, df.block_lo));
        on = true;
        rad_note(b, "Inkling 2 DFlash2 drafter: %lld layers at absolute %d.., %lld heads / %lld kv x "
                    "%lld, ffn %lld, a %lld-token window; one forward proposes %s of %lld through "
                    "the candidate selector over the target's head",
                 (long long)dg.n_layer, first, (long long)dg.n_head, (long long)dg.n_head_kv,
                 (long long)dg.head_dim, (long long)dg.n_ff, (long long)dc.window,
                 tree ? "a tree" : "a chain", (long long)nodes);
        return RAD_OK;
    }
};
