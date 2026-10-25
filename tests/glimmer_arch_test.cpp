#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/muse_glimmer/muse_glimmer.cpp"

TEST(glimmer_keeps_global_attention_unrotated_and_uses_sandwich_norms) {
    const char* keys[] = {"muse-glimmer.block_count", "muse-glimmer.attention.sliding_window",
        "muse-glimmer.attention.sliding_window_pattern", "muse-glimmer.logit_scale",
        "muse-glimmer.final_logit_softcapping"};
    const char* vals[] = {"8", "2048", "4", "0.1961161345243454", "20"};
    RadModelMeta meta{}; meta.arch_id="muse-glimmer"; meta.quant="";
    meta.n_layers=8; meta.n_embd=6656; meta.n_head=32; meta.n_head_kv=2;
    meta.head_dim=128; meta.n_ff=19968; meta.n_vocab=202048;
    meta.n_ctx_train=131072; meta.rms_eps=1e-5f; meta.rope_theta=500000; meta.rope_scale=1;
    meta.n_kv=5; meta.kv_key=keys; meta.kv_val=vals;
    RadBuilder b; auto ctx=build_ctx();
    CHECK_OK(muse_glimmer::declare(&b, &meta, &ctx));
    const auto& m=muse_glimmer::models[0];
    CHECK_EQ(b.kv_groups.size(), size_t(2));
    CHECK_EQ(b.kv_groups[m.sliding-1].d.window, int64_t(2048));
    CHECK_EQ(b.kv_groups[m.full-1].d.kind, int(RAD_KV_FULL));
    for (int l=0;l<8;++l) {
        const auto& a=m.layers[l];
        CHECK_EQ(a.kv, (l+1)%4 ? m.sliding:m.full);
        CHECK_EQ(a.rq!=0, (l+1)%4!=0);
        CHECK_EQ(a.rk!=0, (l+1)%4!=0);
        if(a.rq) {
            CHECK_EQ(param(b.op_of(a.rq),"mode")->sval,std::string("gptj"));
            CHECK_EQ(param(b.op_of(a.rk),"mode")->sval,std::string("gptj"));
        }
        CHECK(a.norm_post!=0 && a.norm_fpost!=0 && a.add!=a.fadd);
        CHECK_EQ(b.op_of(a.norm_post)->op, std::string("rmsnorm"));
        CHECK_EQ(b.op_of(a.norm_fpost)->op, std::string("rmsnorm"));
    }
    CHECK_EQ(b.op_of(m.cap)->op, std::string("logit_softcap"));
    ctx.world_size=2;
    CHECK_EQ(muse_glimmer::declare(&b, &meta, &ctx), int(RAD_E_UNSUPPORTED));
}

TEST(glimmer_dflash2_declares_matching_taps_and_scaled_capped_head) {
    const char* keys[] = {"muse-glimmer.block_count","muse-glimmer.attention.sliding_window","muse-glimmer.attention.sliding_window_pattern","muse-glimmer.logit_scale","muse-glimmer.final_logit_softcapping","draft.architectures","draft.attention_bias","draft.attention_dropout","draft.bos_token_id","draft.is_causal","draft.dflash_config.block_size","draft.dflash_config.conv_group_size","draft.dflash_config.conv_kernel_size","draft.dflash_config.final_logit_softcapping","draft.dflash_config.mask_token_id","draft.dflash_config.output_multiplier","draft.dflash_config.selector_rank","draft.dflash_config.selector_top_k","draft.dflash_config.target_layer_ids","draft.dtype","draft.eos_token_id","draft.head_dim","draft.hidden_act","draft.hidden_size","draft.initializer_range","draft.intermediate_size","draft.layer_types","draft.max_position_embeddings","draft.max_window_layers","draft.model_type","draft.num_attention_heads","draft.num_hidden_layers","draft.num_key_value_heads","draft.num_target_layers","draft.pad_token_id","draft.rms_norm_eps","draft.rope_parameters.rope_theta","draft.rope_parameters.rope_type","draft.sliding_window","draft.tie_word_embeddings","draft.transformers_version","draft.use_cache","draft.use_sliding_window","draft.vocab_size"};
    const char* vals[] = {"52","2048","4","0.1961161345243454","20","DFlash2DraftModel","0","0.0","200000","0","16","16","2","20.0","201818","0.19611613513818404","256","16","1 13 25 37 49","bfloat16","200001","128","silu","6656","0.02","19968","sliding_attention sliding_attention sliding_attention sliding_attention sliding_attention","131072","5","qwen3","32","5","8","52","200018","1e-05","500000.0","default","2048","0","5.15.0","0","1","202048"};
    RadModelMeta meta{}; meta.arch_id="muse-glimmer"; meta.quant="";
    meta.n_layers=52; meta.n_embd=6656; meta.n_head=32; meta.n_head_kv=2;
    meta.head_dim=128; meta.n_ff=19968; meta.n_vocab=202048;
    meta.n_ctx_train=131072; meta.rms_eps=1e-5f; meta.rope_theta=500000; meta.rope_scale=1;
    meta.n_kv=sizeof(keys)/sizeof(keys[0]); meta.kv_key=keys; meta.kv_val=vals;
    RadArchProbe probe{}; CHECK_OK(muse_glimmer::probe(&meta,&probe));
    CHECK_EQ(probe.draft_depth,15); CHECK_EQ(probe.draft_depth_fixed,1);
    RadBuilder b; auto ctx=build_ctx(); ctx.max_spec=15; ctx.max_seqs=1;
    CHECK_OK(muse_glimmer::declare(&b,&meta,&ctx));
    const auto& m=muse_glimmer::models[0];
    CHECK(m.have_df); CHECK_EQ(m.n_taps,5);
    const int taps[]={1,13,25,37,49};
    for(int i=0;i<5;++i) CHECK_EQ(m.tap_layer[i],taps[i]);
    CHECK_EQ(m.df.cfg.block,int64_t(16));
    CHECK_NEAR(m.df.cfg.output_multiplier,0.19611613513818404,1e-12);
    CHECK_EQ(m.df.cfg.logit_softcap,20.0);
    CHECK(m.df.op_dtransform!=0);
    CHECK_EQ(b.kv_groups[m.kv_draft-1].d.window,int64_t(2048));
    // Run both paths through the operand/KV recorder, not just declaration.
    auto input=rad_fake::kit(b,{1},{}); auto batch=input->b;
    RadCtx cctx{.b=&b,.batch=&batch};
    muse_glimmer::step(&cctx,&batch);
    CHECK(cctx.step_fail.empty());
    CHECK_LINT(b,&cctx);
}
RAD_TEST_MAIN()
