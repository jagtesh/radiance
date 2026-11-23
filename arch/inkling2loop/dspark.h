// Inkling2 DSpark: three dense bidirectional layers and the rnn_hidden head.
// The target and draft run on the same stream, so their temporary buffers can
// be shared. Only the target taps and the recurrent conditioning ring cross passes.
struct DSpark {
    static constexpr int trained_block = 8, first = 48, rank = 256;
    int block = trained_block, depth = trained_block - 1, ring = trained_block;
    int nodes = 0;
    rad_buf parents = 0;
    // --draft-coupling: the sampled chain's draw and per-round laws (abi/rad_spechub.h).
    rad_buf couple_draws = 0, couple_state = 0;
    struct Layer {
        OpWeight ck, cv, cn, an, fn, q, k, v, qn, kn, out, gate, up, down;
        rad_weight gain = 0;
        rad_op mix = 0, attention = 0;
    } layers[3];
    rad_buf taps[4]{}, conditioning = 0, gate = 0, up = 0, tokens = 0, base_logits = 0;
    rad_weight fuse = 0, mask = 0, recurrent_gain = 0, emb = 0, proj = 0, bias = 0, fold = 0,
               fold_bias = 0;
    OpWeight norm;
    rad_op embed = 0, recurrent_mix = 0, act = 0, store = 0, rq = 0, rk = 0, markov = 0;
    rad_kvgroup kv = 0;
    OpWeight head4;     // radiance.draft.head_int4: the draft's base scores over an int4 output table

    template <class M>
    int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx, M& m) {
        auto g = m.g;
        const int E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), D = g.head_dim, T = g.max_tok;
        const int F = rad_meta_geti(meta, "mtp_config.intermediate_size", 0);
        const int window = rad_meta_geti(meta, "mtp_config.sliding_window_size", 0);
        const int padded = rad_meta_geti(meta, "text_config.vocab_size", 0);
        g.theta = rad_meta_getf(meta, "mtp_config.rope_theta", 0);
        block = rad_meta_geti(meta, "radiance.draft.query_block", ctx->max_spec + 1);
        if (!block)
            block = trained_block;
        nodes = block - 1;
        // Coupling is defined on a chain: one sampled path, so no tree beside it.
        const bool coupled = ctx->draft_coupling != 0;
        const bool tree = ctx->draft_tree && !coupled;
        if (tree) block = trained_block;
        depth = block - 1;
        // The verifier can accept a longer CPU lookup than the neural query.
        // Keep conditioning for every possible committed prefix of that verify.
        ring = ctx->max_spec < trained_block ? trained_block : 16;
        if (nodes < depth || nodes > ctx->max_spec || (block != trained_block && block != 16) || depth > ctx->max_spec ||
            ctx->max_spec >= ring || ctx->max_seqs != 1 || T < ring)
            return RAD_E_UNSUPPORTED;
        if (E != 2304 || D != 128 || F <= 0 || window <= 0 || padded < g.n_vocab || g.theta <= 0 ||
            rad_meta_geti(meta, "mtp_config.block_size", 0) != trained_block ||
            rad_meta_geti(meta, "mtp_config.num_hidden_layers", 0) != 3 ||
            rad_meta_geti(meta, "mtp_config.hidden_size", 0) != E ||
            rad_meta_geti(meta, "mtp_config.num_attention_heads", 0) != g.n_head ||
            rad_meta_geti(meta, "mtp_config.num_key_value_heads", 0) != g.n_head_kv ||
            rad_meta_geti(meta, "mtp_config.head_dim", 0) != D ||
            rad_meta_geti(meta, "mtp_config.markov_rank", 0) != rank ||
            strcmp(rad_meta_gets(meta, "mtp_config.markov_head_type", ""), "rnn_hidden") ||
            strcmp(rad_meta_gets(meta, "mtp_config.target_layer_ids", ""), "5 23 41 48") ||
            strcmp(rad_meta_gets(meta, "mtp_config.local_layer_ids", ""), "0 2") ||
            rad_meta_getf(meta, "mtp_config.rms_norm_eps", 0) != 1e-6 ||
            rad_meta_geti(meta, "mtp_config.q_bias", 0) ||
            rad_meta_geti(meta, "mtp_config.o_bias", 0))
            return RAD_E_FORMAT;
        auto& nm = m.nm;
        auto typed = [&](const char* name, uint32_t dt, std::initializer_list<int64_t> dims) {
            map_copy(b, name, name);
            return decl_w(b, name, dt, dims, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
        };
        auto weight = [&](const char* name, std::initializer_list<int64_t> dims) {
            return typed(name, RAD_BF16, dims);
        };
        // Container meta radiance.draft.int4: the projections are stored as block-scaled int4
        // and run on gemm_int4; the bf16 matrices are not declared, so they are not loaded.
        // 2: NAME.i4 the packed nibbles (u8 [N, K / 2]) and NAME.i4e an exponent a 32 of K
        // (i8 [N, K / 32]). 1: the first containers, the same bytes as bf16-typed planes
        // NAME.int4 and NAME.int4_exp.
        const int int4 = rad_meta_geti(meta, "radiance.draft.int4", 0);
        auto packed = [&](const char* name, int n, int k, rad_weight* we) {
            if (int4 == 1) {
                *we = weight(nm.f("%s.int4_exp", name), {n, k / 64});
                return weight(nm.f("%s.int4", name), {n, k / 4});
            }
            *we = typed(nm.f("%s.i4e", name), RAD_I8, {n, k / 32});
            return typed(nm.f("%s.i4", name), RAD_U8, {n, k / 2});
        };
        auto linear = [&](const char* name, int n, int k, int rows) {
            if (int4) {
                rad_weight we = 0;
                auto w4 = packed(name, n, k, &we);
                return OpWeight{RAD_OP(b, "gemm_int4",
                                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n),
                                                  RAD_INT("K", k), RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(w4, we)),
                                w4, we};
            }
            auto w = weight(name, {n, k});
            return OpWeight{RAD_OP(b, "gemm_nt",
                                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n),
                                              RAD_INT("K", k), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(w)),
                            w};
        };
        auto rms = [&](const char* name, int width, int rows) {
            auto w = weight(name, {width});
            return OpWeight{RAD_OP(b, "rmsnorm",
                                   RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                              RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                                   RAD_WEIGHTS(w)),
                            w};
        };
        auto buf = [&](const char* name, int width, int rows) {
            return decl_b(b, name, RAD_BF16, {rows, width}, RAD_BUF_PERSIST);
        };
        for (int j = 0; j < 4; ++j)
            taps[j] = buf(nm.f("dspark.tap.%d", j), E, T);
        conditioning = buf("dspark.conditioning", E, ring);
        gate = buf("dspark.gate", F, block);
        up = buf("dspark.up", F, block);
        base_logits = decl_b(b, "dspark.base_logits", RAD_F32, {depth, g.n_vocab}, RAD_BUF_PERSIST);
        tokens = decl_b(b, "dspark.tokens", RAD_I32, {1, nodes}, RAD_BUF_PERSIST);
        if (tree)
            parents = decl_b(b, "dspark.parents", RAD_I32, {1, nodes}, RAD_BUF_PERSIST);
        if (coupled) {
            if (nodes != depth || depth > RAD_MTP_COUPLE_MAX_ROUNDS)
                return RAD_E_UNSUPPORTED;
            couple_draws = decl_b(b, "dspark.mtp_couple_draws", RAD_U32,
                                  {1, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
            couple_state = decl_b(b, "dspark.mtp_couple_state", RAD_U32,
                                  {depth, 1, RAD_MTP_COUPLE_STATE_WORDS}, RAD_BUF_PERSIST);
            if (!couple_draws || !couple_state)
                return RAD_E_INVAL;
            if (ctx->draft_tree)
                rad_note(b, "DSpark: --draft-coupling samples a chain; the drafter proposes no tree");
        }
        g.n_layer = 3;
        // A full paged group allows local and global layers to share block tables.
        // The two local attention ops enforce their trained window at the block anchor.
        RAD_ARCH_TRY(drafter_kv_group(b, m.nm, ctx, g, 0, first, &kv));
        fuse = weight("fuse_weight", {4, 4});
        mask = weight("mask_embed", {E});
        embed =
            RAD_OP(b, "inkling_draft_embed",
                   RAD_PARAMS(RAD_RANGE("M", 1, block), RAD_INT("n", E), RAD_STR("dtype", "bf16")),
                   RAD_WEIGHTS(m.embed.w, m.embnorm.w, mask));
        auto mix = [&](int j, rad_weight gain) {
            return RAD_OP(b, "inkling_draft_mix",
                          RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E), RAD_INT("query", j),
                                     RAD_STR("dtype", "bf16")),
                          RAD_WEIGHTS(fuse, gain));
        };
        for (int j = 0; j < 3; ++j) {
            auto& a = layers[j];
            auto name = [&](const char* s) { return nm.f("layers.%d.%s.weight", j, s); };
            a.gain = weight(name("dflare_norm"), {E});
            a.mix = mix(j, a.gain);
            a.ck = linear(name("self_attn.k_proj_ctx"), K, E, T);
            a.cv = linear(name("self_attn.v_proj_ctx"), K, E, T);
            a.cn = rms(name("self_attn.k_norm_ctx"), D, T * g.n_head_kv);
            a.an = rms(name("input_layernorm"), E, block);
            a.fn = rms(name("post_attention_layernorm"), E, block);
            a.q = linear(name("self_attn.q_proj"), Q, E, block);
            a.k = linear(name("self_attn.k_proj"), K, E, block);
            a.v = linear(name("self_attn.v_proj"), K, E, block);
            a.qn = rms(name("self_attn.q_norm"), D, block * g.n_head);
            a.kn = rms(name("self_attn.k_norm"), D, block * g.n_head_kv);
            a.out = linear(name("self_attn.o_proj"), E, Q, block);
            a.gate = linear(name("mlp.gate_proj"), F, E, block);
            a.up = linear(name("mlp.up_proj"), F, E, block);
            a.down = linear(name("mlp.down_proj"), E, F, block);
            a.attention = RAD_OP(
                b, "inkling_block_attn",
                RAD_PARAMS(RAD_RANGE("M", 1, block), RAD_INT("n", Q), RAD_INT("heads", g.n_head),
                           RAD_INT("window", j == 1 ? 0 : window),
                           RAD_INT("block_size", RAD_KV_BLOCK), RAD_STR("dtype", "bf16")),
                RAD_NOWEIGHTS);
        }
        rq = decl_rope(b, g, block, D, g.n_head, 0, D, "neox");
        rk = decl_rope(b, g, T, D, g.n_head_kv, 0, D, "neox");
        store = RAD_OP(b, "kv_store",
                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", D),
                                  RAD_INT("n_head_kv", g.n_head_kv),
                                  RAD_INT("block_size", RAD_KV_BLOCK), RAD_STR("kv_dtype", "bf16")),
                       RAD_NOWEIGHTS);
        act = RAD_OP(b, "act_mul",
                     RAD_PARAMS(RAD_RANGE("M", 1, block), RAD_INT("n", F), RAD_STR("act", "silu"),
                                RAD_STR("dtype", "bf16")),
                     RAD_NOWEIGHTS);
        norm = rms("norm.weight", E, block);
        // radiance.draft.head_int4 = 1: the draft's base scores read an int4 copy of the output
        // table (half the 8-bit table's bytes); the target's own scores keep the stored table.
        if (m.head.w_exp) {
            head4 = m.head;         // the target's scores are on the int4 table already
        } else if (rad_meta_geti(meta, "radiance.draft.head_int4", 0)) {
            auto we = typed("model.llm.unembed.weight.i4e", RAD_I8, {g.n_vocab, E / 32});
            auto w4 = typed("model.llm.unembed.weight.i4", RAD_U8, {g.n_vocab, E / 2});
            head4 = OpWeight{RAD_OP(b, "gemm_int4",
                                    RAD_PARAMS(RAD_RANGE("M", 1, block), RAD_INT("N", g.n_vocab),
                                               RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(w4, we)),
                             w4, we};
        }
        recurrent_gain = weight("markov_head.dflare_norm.weight", {E});
        recurrent_mix = mix(3, recurrent_gain);
        emb = weight("markov_head.markov_w1.weight", {padded, rank});
        proj = weight("markov_head.rnn_proj.weight", {3 * rank, 2 * rank + 2 * E});
        bias = weight("markov_head.rnn_proj.bias", {3 * rank});
        fold = weight("markov_head.fold.weight", {g.n_vocab, rank});
        fold_bias = weight("markov_head.fold.bias", {g.n_vocab});
        // The temperature of the law Q the coupled chain samples from. Any value keeps the
        // output exact; RADIANCE_DRAFT_QTEMP overrides it, as it does DFlash2's.
        double q_temp = 1.0;
        if (const char* e = std::getenv("RADIANCE_DRAFT_QTEMP")) {
            const double v = std::atof(e);
            if (v > 0.0 && v <= 100.0) q_temp = v;
        }
        // --draft-tree-floor reaches declare through the environment, as --draft-q-temp does
        // (RadBuildCtx has no field for it): the least path probability, under the drafter's own
        // full softmax, at which a tree node past the first is proposed. With neither option
        // the op is declared with its five parameters, exactly as before.
        double floor = 0;
        if (tree)
            if (const char* e = std::getenv("RADIANCE_DRAFT_TREE_FLOOR")) floor = std::strtod(e, nullptr);
        if (!(floor >= 0 && floor < 1))
            return RAD_E_INVAL;
        // The tree scores a shortlist taken once from the base scores (tree_short), not the whole
        // vocabulary for every node; RADIANCE_DRAFT_TREE_SHORT=0 keeps the full scan.
        bool brief = tree;
        if (const char* e = std::getenv("RADIANCE_DRAFT_TREE_SHORT")) brief = tree && *e != '0';
        RadParam markov_params[8] = {
            RAD_RANGE("M", 1, depth), RAD_INT("n", E), RAD_INT("vocab", g.n_vocab),
            RAD_F64("cap", rad_meta_getf(meta, "text_config.final_logit_softcapping", 0)),
            RAD_STR("dtype", "bf16")};
        int n_markov = 5;
        if (coupled) markov_params[n_markov++] = RAD_F64("q_temp", q_temp);
        if (floor > 0) markov_params[n_markov++] = RAD_F64("tree_floor", floor);
        if (brief) markov_params[n_markov++] = RAD_INT("tree_short", 1);
        const rad_weight markov_weights[] = {emb, proj, bias, fold, fold_bias};
        markov = rad_decl_op(b, "inkling_markov", markov_params, n_markov, markov_weights, 5);
        RadDrafterDecl d{};
        d.name = "inkling-dspark";
        d.kind = RAD_DRAFT_BLOCK;
        d.block = block;
        d.depth = nodes;
        d.proposal = tokens;
        d.proposal_pitch = nodes;
        d.mask_token = 0; // Mask positions embed the learned vector independently of token ID.
        RAD_ARCH_TRY(rad_declare_drafter(b, &d));
        return parents ? rad_drafter_tree(b, parents) : RAD_OK;
    }

    template <class M> void step(RadCtx* c, const RadBatch* batch, M& m) const {
        const bool query = batch->draft_pass > 0;
        const int T = batch->n_tok;
        if (batch->n_seq != 1 || (query && (T != block || batch->n_out != depth))) {
            rad_step_fail(c, "Invalid Inkling DSpark block geometry");
            return;
        }
        const auto& g = m.g;
        auto rows = [&](rad_buf x) { return brows(x, T); };
        auto apply = [&](OpWeight w, rad_buf x, rad_buf y) {
            if (w.w_exp) {
                RAD_ISSUE_N(c, w.op, T, rows(x), RAD_W(w.w), RAD_W(w.w_exp), rows(y));
                return;
            }
            RAD_ISSUE_N(c, w.op, T, rows(x), RAD_W(w.w), rows(y));
        };
        auto head_norm = [&](OpWeight w, rad_buf x, int heads) {
            auto view = RAD_P_T2(rad_buf_ptr(c, x), RAD_BF16, T * heads, g.head_dim);
            RAD_ISSUE_N(c, w.op, T * heads, view, RAD_W(w.w), view);
        };
        auto pos = praw(batch->positions, RAD_I32, T);
        auto ids = praw(batch->token_ids, RAD_I32, T);
        auto mix = [&](rad_op op, rad_weight gain, RadOperand positions, RadOperand out,
                       RadOperand slots = RAD_NONE) {
            RAD_ISSUE_N(c, op, T, rows(taps[0]), rows(taps[1]), rows(taps[2]), rows(taps[3]),
                        RAD_W(fuse), RAD_W(gain), positions, out, slots);
        };
        auto* kbatch = kv_batch(batch, kv);
        if (query)
            RAD_ISSUE_N(c, embed, T, ids, RAD_W(m.embed.w), RAD_W(m.embnorm.w), RAD_W(mask),
                        rows(m.x));
        for (int j = 0; j < 3; ++j) {
            auto& a = layers[j];
            if (query) {
                apply(a.an, m.x, m.mixed[0]);
                apply(a.q, m.mixed[0], m.q);
                head_norm(a.qn, m.q, g.n_head);
                RAD_ISSUE_N(c, rq, T, rows(m.q), pos);
            } else {
                mix(a.mix, a.gain, RAD_NONE, rows(m.mixed[0]));
            }
            apply(query ? a.k : a.ck, m.mixed[0], m.k);
            apply(query ? a.v : a.cv, m.mixed[0], m.v);
            head_norm(query ? a.kn : a.cn, m.k, g.n_head_kv);
            RAD_ISSUE_N(c, rk, T, rows(m.k), pos);
            RAD_ISSUE_N(c, store, T, rows(m.k), rows(m.v), praw(kbatch->slot_mapping, RAD_I32, T),
                        kv_cache(kv, first + j));
            if (!query)
                continue;
            RAD_ISSUE_N(c, a.attention, T, rows(m.q), kv_cache(kv, first + j),
                        praw2(kbatch->block_table, RAD_I32, 1, kbatch->block_table_pitch),
                        praw(kbatch->seqused, RAD_I32, 1), praw(batch->cu_seqlens, RAD_I32, 2),
                        rows(m.heads.x));
            apply(a.out, m.heads.x, m.delta);
            RAD_ISSUE_N(c, m.add, T, rows(m.x), rows(m.delta), rows(m.x));
            apply(a.fn, m.x, m.mixed[0]);
            apply(a.gate, m.mixed[0], gate);
            apply(a.up, m.mixed[0], up);
            RAD_ISSUE_N(c, act, T, rows(gate), rows(up), rows(gate));
            apply(a.down, gate, m.delta);
            RAD_ISSUE_N(c, m.add, T, rows(m.x), rows(m.delta), rows(m.x));
        }
        if (!query) {
            mix(recurrent_mix, recurrent_gain, pos, brows(conditioning, ring),
                parents ? praw(kbatch->slot_mapping, RAD_I32, T) : RAD_NONE);
            return;
        }
        apply(norm, m.x, m.mixed[0]);
        RAD_ISSUE_N(c, m.gather, depth, rows(m.mixed[0]), praw(batch->out_ids, RAD_I32, depth),
                    brows(m.gathered, depth));
        if (head4.op)
            RAD_ISSUE_N(c, head4.op, depth, brows(m.gathered, depth), RAD_W(head4.w),
                        RAD_W(head4.w_exp), brows(base_logits, depth));
        else
            RAD_ISSUE_N(c, m.head.op, depth, brows(m.gathered, depth), RAD_W(m.head.w),
                        brows(base_logits, depth));
        RAD_ISSUE_N(c, markov, depth, brows(m.gathered, depth), brows(conditioning, ring),
                    brows(base_logits, depth), pos, ids, RAD_W(emb), RAD_W(proj), RAD_W(bias),
                    RAD_W(fold), RAD_W(fold_bias), brows(tokens, 1), parents ? brows(parents, 1) : RAD_NONE,
                    couple_state ? praw(batch->seq_ids, RAD_I32, batch->n_seq) : RAD_NONE,
                    couple_state ? brows(couple_draws, 1) : RAD_NONE,
                    couple_state ? RAD_B(couple_state) : RAD_NONE);
    }
};
