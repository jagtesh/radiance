/* mossimage -- MOSS-Image (Base and SFT): text to an RGB image.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (OpenMOSS's MOSSImagePipeline, pipeline_moss_image.py):
 *
 *   Conditioning network: Qwen3.5-9B over the prompt in its chat template with thinking on; the
 *   generator reads the last hidden state of every token, 4096 wide. It is not in the container:
 *   the rows come from the --image-encoder-url service into `te.taps` (core/gen).
 *
 *   Denoiser: a 4.8B single-stream diffusion transformer, 42 blocks at width 3072, 24 heads,
 *   feed-forward 8192. The text first goes through `text_embedder`: a linear to the DiT's width and
 *   two unmodulated blocks over the text alone (biased linears). The 42 blocks then run one joint
 *   sequence of text and image, every row modulated by the step's timestep:
 *   `h += gate_a attn(norm1(h)(1 + scale_a) + shift_a)`, `h += gate_f ffn(norm2(h)(1 + scale_f) +
 *   shift_f)`, the six rows one projection of the timestep embedding shared by every block. Norms
 *   are plain RMS norms with a gain; attention is multi-head with q/k RMS norms and a four-axis
 *   rotary, 16 frequencies an axis over NeoX pairs: (0, text index, row, column), an image token
 *   at (0, T, row - (H-1)/2, column - (W-1)/2) for T text tokens and a text token at (0, i, 0, 0).
 *   The core lays the same positions out shifted by -T on the text axis (the rotary only sees
 *   differences). The feed-forward is SiTU: 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25) over one
 *   [up | gate] projection, stored here as [gate | up] for the `situ` op.
 *
 *   Since the text rows change with the step, nothing is cached: the conditioning pass leaves the
 *   text embedder's rows in each lane's store and every denoising step runs them with the image
 *   (the core's JOINT_STEP layout).
 *
 *   Decoder: FLUX.2's VAE, 32 latent channels at 8x, a token 2 x 2 of its pixels (128 values) under
 *   the VAE's batch-norm statistics. Not in this plugin: the DECODE pass hands the latent as it is
 *   to the driver, which sends it to the --image-vae-url service.
 *
 * Sampling: flow Euler at a fixed shift of 5, 50 steps, guidance 3 as uncond + s (cond - uncond)
 * with an empty negative prompt, and the negative branch run without block 22
 * (`pipeline.uncond_skip_layers`).
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * The 42 blocks' six linears are LinearFP8s (rad_fp8.h): bf16, block fp8, MXFP4, M2XFP4 or rotated
 * int8, whatever the container holds for the first block's q|k|v. The text embedder, the timestep
 * MLP, the modulations, the input and output projections stay bf16.
 *
 * Rotated int8 (Model::i8): weights in the 128-wide Hadamard domain (libquant's
 * `transform=fwht128`) on the int8 grid, at IQ8R's u8 scale per [1 x 256] under a bf16 one a row
 * (Model::g8 256, libr4d's gemm_iq8r rows) or at a scale per [1 x 128] -- int8 codes, or the
 * narrower IQR forms (a computed trellis down each column, libr4d's gemm_iqr rows) that decode to
 * that grid. The linears are gemm_nt_q at i8a8h, and every activation they read carries int8
 * codes of the rotated row with an f32 scale per (token, g8), written by its producer: the
 * modulated norms' rms_mod_had_quant_i8g where a library serves it (rms_mod then
 * had_quant_act_i8g where not), and had_quant_act_i8g after the attention and after SiTU, which
 * has no rotating fused form.
 */
#include <arch/rad_arch.h>
#include <arch/rad_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mossimage {

using namespace rad::arch;

/* A declare that stops says where: most of its steps return a bare status. */
#define MOSS_FAIL(code) do { \
        fprintf(stderr, "radiance: mossimage: declare stopped at line %d\n", __LINE__); \
        return (code); } while (0)
#define MOSS_TRY(expr) do { int _s = (expr); if (_s < 0) { \
        fprintf(stderr, "radiance: mossimage: declare stopped at line %d: %s\n", __LINE__, #expr); \
        return _s; } } while (0)

/* The largest image: 2048 x 2048 pixels, 16384 latent tokens. */
enum { kMaxImageTokens = 16384 };
/* The longest conditioning in rows (the reference takes up to 4096 tokens; prompts are far
 * shorter, and the store is this many rows a lane a branch). */
enum { kCondRows = 1024 };
enum { kMaxLanes = 4 };
enum { kTextDim = 4096 };

enum : int {
    kGrpText = 1000,   /* the text embedder: its projection, then its blocks kGrpText + 1.. */
    kGrpDit  = 2000,   /* the DiT's model-level weights; its blocks kGrpDit + 1.. */
};

struct TextBlock {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    rad_weight w_qkv = 0, b_qkv = 0, w_o = 0, b_o = 0, w_gu = 0, b_gu = 0, w_dn = 0, b_dn = 0;
    rad_op op_n1 = 0, op_qkv = 0, op_qkr = 0, op_attn = 0, op_o = 0, op_add1 = 0;
    rad_op op_n2 = 0, op_gu = 0, op_dn = 0, op_add2 = 0;
    GateQuantFP8 gq{};
};

struct DitLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    LinearFP8  qkv{}, o{}, gate_up{}, down{};
    QuantFP8   q_attn{};
    /* Rotated int8 without rms_mod_had_quant_i8g: the modulated norms' quantisers over their bf16
     * planes. */
    QuantFP8   q_n1{}, q_n2{};
    GateQuantFP8 gq{};
    rad_op     op_n1 = 0, op_n2 = 0, op_qkr = 0, op_attn = 0;
    bool       skip_uncond = false;
    /* The GPTQ calibration (RADIANCE_CALIB_DIR): the Gram of each linear's bf16 input. */
    CalibTap   tap_qkv{}, tap_o{}, tap_gu{}, tap_dn{};
    bool       calib = false;
};

struct Model {
    Names nm{""};
    Geom  gd{}, gt{};          /* the DiT's geometry; the text embedder's (bf16, cond rows) */
    int64_t C = 128;           /* latent values a token */
    int64_t cond_rows = kCondRows;
    /* The block linears are rotated int8 (i8a8h), read off qkv0's encoding: every quantised
     * activation is then an int8 pair of the rotated row (ActFP8::q8_fed, q8_rot), one scale per
     * (token, g8): 128, or 256 for IQ8R (linear_w8h_group). */
    bool    i8 = false;
    int64_t g8 = RAD_FP8_BLOCK;
    /* Where a library serves rms_mod_had_quant_i8g, the modulated norms write the rotated int8
     * codes in their own pass (no q_n1, q_n2). */
    bool    norm_i8 = false;

    /* ---- the text embedder */
    rad_buf b_taps = 0;        /* [cond_rows, 4096] the encoder's rows, PERSIST */
    rad_weight w_tp = 0, b_tp = 0;
    rad_op  op_tp = 0, op_store = 0;
    rad_buf b_tx = 0, b_ta = 0, b_tqkv = 0, b_tattn = 0, b_to = 0, b_tgu = 0;
    ActFP8  a_tf{};
    std::vector<TextBlock> tb;

    /* ---- the timestep */
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0, w_mod = 0, b_mod = 0, w_head = 0, b_head = 0;
    rad_op  op_temb = 0, op_t1 = 0, op_tg = 0, op_t2 = 0, op_mod = 0, op_head = 0;
    rad_buf b_tproj = 0, b_te1 = 0, b_te1g = 0, b_temb = 0, b_tmod = 0, b_fmod = 0;

    /* ---- the DiT */
    rad_weight w_imgin = 0, b_imgin = 0;
    rad_op  op_randn = 0, op_lgather = 0, op_imgin = 0, op_join = 0, op_g2 = 0, op_gimg = 0;
    rad_op  op_zero = 0;       /* a skipped block's branch output, zeroed for its entries */
    rad_buf b_lat = 0, b_himg = 0, b_h = 0, b_qkv = 0, b_ao = 0, b_gu = 0, b_hi = 0;
    ActFP8  a_hm{}, a_attn{}, a_ffn{};
    std::vector<DitLayer> dit;
    LinearFP8 qkv0{};
    rad_weight w_fn = 0, w_pout = 0;
    rad_op  op_fn = 0, op_pout = 0, op_euler = 0;
    rad_buf b_fz = 0, b_v = 0;
    bool    any_skip = false;

    /* ---- the per-image state and the conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_store = 0;

    /* ---- the latent handed to the VAE */
    rad_buf b_dl2 = 0, b_img = 0;
    rad_op  op_dn = 0;
    std::string bn_std, bn_mean;

    /* ---- the calibration tap: on while `tap_live`, over the blocks RADIANCE_CALIB_LAYERS names
     * (a mutable count: step() reads the model const) */
    bool    calib = false;
    mutable bool tap_live = false;
    mutable long long calib_rows = 0;
};

static Model g_model[MAX_RANKS];

/* A space-separated list off the container (rad-convert flattens arrays that way). */
static std::vector<double> meta_list(const RadModelMeta* m, const char* key) {
    std::vector<double> v;
    const char* s = rad_meta_gets(m, key, nullptr);
    while (s && *s) {
        char* e = nullptr;
        const double x = std::strtod(s, &e);
        if (e == s) { ++s; continue; }
        v.push_back(x);
        s = e;
    }
    return v;
}

static rad_weight wcopy(RadBuilder* b, const char* dn, const char* src, uint32_t dtype,
                        std::initializer_list<int64_t> shape, int access, int group) {
    if (map_copy(b, dn, src) < 0) return 0;
    return decl_w(b, dn, dtype, shape, access, RAD_SHARD_NONE, grp_layer(group));
}

/* A bf16 linear with a bias, read whole. */
static rad_op bias_op(RadBuilder* b, int64_t N, int64_t K, int64_t rows, rad_buf in, rad_buf out,
                      rad_weight w, rad_weight bias) {
    if (!w || !bias) return 0;
    return rw(b, RAD_OP(b, "gemm_nt_bias",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w, bias)),
              { in }, { out });
}

static rad_op dense_bias(RadBuilder* b, Names& nm, const char* dn, const char* src, int64_t N,
                         int64_t K, int64_t rows, rad_buf in, rad_buf out, rad_weight* w,
                         rad_weight* bias, int access, int group) {
    *w = wcopy(b, nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), RAD_BF16, { N, K }, access,
               group);
    *bias = wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_BF16, { N }, access, group);
    return bias_op(b, N, K, rows, in, out, *w, *bias);
}

static rad_op unary(RadBuilder* b, const char* op, int64_t rows, int64_t n, rad_buf in,
                    rad_buf out) {
    return rw(b, RAD_OP(b, op, RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                          RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in }, { out });
}

static rad_op add_op(RadBuilder* b, int64_t rows, int64_t n, rad_buf a, rad_buf c, rad_buf y) {
    return rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { a, c }, { y });
}

static rad_op rms_op(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_weight w, rad_buf x,
                     rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

/* q/k RMS norms and the four-axis rotary over NeoX pairs (`axial`): section c of 16 frequencies
 * on its own ladder, turned by position component c. */
static rad_op qk_rope(RadBuilder* b, const Geom& g, int64_t rows, double theta, rad_weight qn,
                      rad_weight kn, rad_buf qkv) {
    const int64_t hd = g.head_dim, sec = hd / 8;
    char sections[96];
    std::snprintf(sections, sizeof sections, "%lld %lld %lld %lld", (long long)sec, (long long)sec,
                  (long long)sec, (long long)sec);
    return rw(b, RAD_OP(b, "qk_norm_rope",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                   RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                   RAD_F64("theta", theta), RAD_F64("eps", g.eps),
                                   RAD_STR("mode", "axial"), RAD_INT("rotary_dim", hd),
                                   RAD_STR("sections", sections)),
                        RAD_WEIGHTS(qn, kn)),
              { qkv }, { qkv });
}

static rad_op attn_op(RadBuilder* b, const Geom& g, int64_t rows, rad_buf qkv, rad_buf out) {
    return rw(b, RAD_OP(b, "attn_dense",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                   RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                   RAD_STR("dtype", "bf16"),
                                   RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim))),
                        RAD_NOWEIGHTS),
              { qkv }, { out });
}

/* An activation's code pair: E4M3 for block-fp8 and (M2)MXFP4 linears; for rotated int8 ones the
 * int8 pair of the rotated row at the trunk's scale group, which its producer writes and no linear
 * quantises again. Nothing for bf16 linears. */
static int declare_act(RadBuilder* b, Model& m, const Geom& g, ActFP8& a, const char* name,
                       int64_t n) {
    if (m.i8 && !g.w_bf16) {
        a.q8_fed = a.q8_rot = true;
        return a.declare_qs(b, m.nm, g, name, n, 0, true, false, m.g8);
    }
    return a.declare_qs(b, m.nm, g, name, n);
}

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strncmp(arch, "MOSSImage", 9) != 0 && std::strncmp(arch, "MOSImage", 8) != 0) {
        fprintf(stderr, "radiance: mossimage: the container's pipeline is '%s', not MOSS-Image's\n",
                arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.latent_channels", 128) != 128 ||
        rad_meta_geti(meta, "transformer.text_dim", kTextDim) != kTextDim ||
        rad_meta_geti(meta, "transformer.freq_dim", 256) != 256) {
        fprintf(stderr, "radiance: mossimage: the DiT must read 4096-wide text states and "
                        "128-value tokens with a 256-wide timestep embedding\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ================================================================== declare */
static int declare_text(RadBuilder* b, Model& m, double theta) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t P = m.cond_rows, D = g.n_embd, F = g.n_ff;
    const int acc = RAD_ACCESS_PER_REQUEST;
    m.b_tx    = decl_b(b, nm.f("txt.x"), RAD_BF16, { P, D });
    m.b_ta    = decl_b(b, nm.f("txt.a"), RAD_BF16, { P, D });
    m.b_tqkv  = decl_b(b, nm.f("txt.qkv"), RAD_BF16, { P, 3 * D });
    m.b_tattn = decl_b(b, nm.f("txt.attn"), RAD_BF16, { P, D });
    m.b_to    = decl_b(b, nm.f("txt.o"), RAD_BF16, { P, D });
    m.b_tgu   = decl_b(b, nm.f("txt.gate_up"), RAD_BF16, { P, 2 * F });
    m.a_tf.x  = decl_b(b, nm.f("txt.ffn"), RAD_BF16, { P, F });
    m.op_tp = dense_bias(b, nm, "txt.proj", "transformer.text_embedder.proj", D, kTextDim, P,
                         m.b_taps, m.b_tx, &m.w_tp, &m.b_tp, acc, kGrpText);
    if (!m.op_tp) MOSS_FAIL(RAD_E_INVAL);
    m.tb.resize(2);
    for (int i = 0; i < 2; ++i) {
        TextBlock& B = m.tb[(size_t)i];
        const int grp = kGrpText + 1 + i;
        const char* pre = nm.ckpt("transformer.text_embedder.blocks.%d", i);
        const char* dn = nm.f("txt.blk.%d", i);
        B.w_n1 = wcopy(b, nm.f("%s.norm1.weight", dn), nm.ckpt("%s.norm1.weight", pre), RAD_BF16,
                       { D }, acc, grp);
        B.w_n2 = wcopy(b, nm.f("%s.norm2.weight", dn), nm.ckpt("%s.norm2.weight", pre), RAD_BF16,
                       { D }, acc, grp);
        B.w_qn = wcopy(b, nm.f("%s.q_norm.weight", dn), nm.ckpt("%s.q_norm.weight", pre), RAD_BF16,
                       { g.head_dim }, acc, grp);
        B.w_kn = wcopy(b, nm.f("%s.k_norm.weight", dn), nm.ckpt("%s.k_norm.weight", pre), RAD_BF16,
                       { g.head_dim }, acc, grp);
        if (!B.w_n1 || !B.w_n2 || !B.w_qn || !B.w_kn) MOSS_FAIL(RAD_E_INVAL);
        B.op_n1 = rms_op(b, P, D, g.eps, B.w_n1, m.b_tx, m.b_ta);
        B.op_qkv = dense_bias(b, nm, nm.f("%s.qkv", dn), nm.ckpt("%s.qkv", pre), 3 * D, D, P,
                              m.b_ta, m.b_tqkv, &B.w_qkv, &B.b_qkv, acc, grp);
        B.op_qkr = qk_rope(b, g, P, theta, B.w_qn, B.w_kn, m.b_tqkv);
        B.op_attn = attn_op(b, g, P, m.b_tqkv, m.b_tattn);
        B.op_o = dense_bias(b, nm, nm.f("%s.proj", dn), nm.ckpt("%s.proj", pre), D, D, P,
                            m.b_tattn, m.b_to, &B.w_o, &B.b_o, acc, grp);
        B.op_add1 = add_op(b, P, D, m.b_tx, m.b_to, m.b_tx);
        B.op_n2 = rms_op(b, P, D, g.eps, B.w_n2, m.b_tx, m.b_ta);
        /* [gate | up], as `situ` reads them: the two linears joined along their rows. */
        const char* gate = nm.ckpt("%s.ffn_gate", pre);
        const char* up = nm.ckpt("%s.ffn_up", pre);
        MOSS_TRY(map_rows(b, nm.f("%s.gate_up.weight", dn),
                              { { nm.ckpt("%s.weight", gate), 0, F },
                                { nm.ckpt("%s.weight", up), 0, F } }));
        MOSS_TRY(map_rows(b, nm.f("%s.gate_up.bias", dn),
                              { { nm.ckpt("%s.bias", gate), 0, F },
                                { nm.ckpt("%s.bias", up), 0, F } }));
        B.w_gu = decl_w(b, nm.f("%s.gate_up.weight", dn), RAD_BF16, { 2 * F, D }, acc,
                        RAD_SHARD_NONE, grp_layer(grp));
        B.b_gu = decl_w(b, nm.f("%s.gate_up.bias", dn), RAD_BF16, { 2 * F }, acc, RAD_SHARD_NONE,
                        grp_layer(grp));
        B.op_gu = bias_op(b, 2 * F, D, P, m.b_ta, m.b_tgu, B.w_gu, B.b_gu);
        B.gq.situ_gate_cap = 4.0;
        B.gq.situ_up_cap = 25.0;
        MOSS_TRY(B.gq.declare(b, g, m.b_tgu, m.a_tf, F, "silu", P, true));
        B.op_dn = dense_bias(b, nm, nm.f("%s.ffn_down", dn), nm.ckpt("%s.ffn_down", pre), D, F, P,
                             m.a_tf.x, m.b_to, &B.w_dn, &B.b_dn, acc, grp);
        B.op_add2 = add_op(b, P, D, m.b_tx, m.b_to, m.b_tx);
        if (!B.op_n1 || !B.op_qkv || !B.op_qkr || !B.op_attn || !B.op_o || !B.op_add1 ||
            !B.op_n2 || !B.op_gu || !B.op_dn || !B.op_add2)
            MOSS_FAIL(RAD_E_INVAL);
    }
    /* Lane l's branch b at rows (2 l + b) cond_rows: the store's `stride` is two branches. */
    m.op_store = rw(b, RAD_OP(b, "lane_store",
                              RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", D),
                                         RAD_INT("stride", 2 * P), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_tx, m.b_store }, { m.b_store });
    if (!(m.op_store)) MOSS_FAIL(RAD_E_INVAL);
    return RAD_OK;
}

static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m, double theta) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs;
    const int64_t D = g.n_embd, hd = g.head_dim, F = g.n_ff;
    const int64_t C = m.C, L = g.n_layer;
    const double eps = g.eps;
    const int gx = kGrpDit;
    const int64_t NI = std::min<int64_t>(T, 2 * (int64_t)kMaxImageTokens);   /* image rows a pass */

    /* ---- the timestep: [cos | sin] of 1000 t over 256, linear, SiLU, linear; the blocks' shared
     * modulation and the head's, each one projection of it */
    const int64_t te = rad_meta_geti(meta, "transformer.freq_dim", 256);
    m.b_tproj = decl_b(b, nm.f("dit.tproj"), RAD_BF16, { S, te });
    m.b_te1   = decl_b(b, nm.f("dit.te1"), RAD_BF16, { S, D });
    m.b_te1g  = decl_b(b, nm.f("dit.te1g"), RAD_BF16, { S, D });
    m.b_temb  = decl_b(b, nm.f("dit.temb"), RAD_BF16, { S, D });
    m.b_tmod  = decl_b(b, nm.f("dit.tmod"), RAD_BF16, { S, 6 * D });
    m.b_fmod  = decl_b(b, nm.f("dit.fmod"), RAD_BF16, { S, 2 * D });
    m.op_temb = rw(b, RAD_OP(b, "timestep_embed",
                             RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", te),
                                        RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                        RAD_INT("round", 0), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   {}, { m.b_tproj });
    m.op_t1 = dense_bias(b, nm, "dit.t1", "transformer.time_embedding.0", D, te, S, m.b_tproj,
                         m.b_te1, &m.w_t1, &m.b_t1, RAD_ACCESS_PER_TOKEN, gx);
    m.op_tg = unary(b, "silu", S, D, m.b_te1, m.b_te1g);
    m.op_t2 = dense_bias(b, nm, "dit.t2", "transformer.time_embedding.2", D, D, S, m.b_te1g,
                         m.b_temb, &m.w_t2, &m.b_t2, RAD_ACCESS_PER_TOKEN, gx);
    /* The checkpoint's six rows are (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f): rms_mod's
     * [shift | scale] pairs and the gates, in the order the blocks read them. The head's two are
     * (shift, scale). */
    m.op_mod = dense_bias(b, nm, "dit.mod", "transformer.shared_block_modulation", 6 * D, D, S,
                          m.b_temb, m.b_tmod, &m.w_mod, &m.b_mod, RAD_ACCESS_PER_TOKEN, gx);
    m.op_head = dense_bias(b, nm, "dit.head_mod", "transformer.video_head_modulation", 2 * D, D, S,
                           m.b_temb, m.b_fmod, &m.w_head, &m.b_head, RAD_ACCESS_PER_TOKEN, gx);
    if (!m.op_temb || !m.op_t1 || !m.op_tg || !m.op_t2 || !m.op_mod || !m.op_head)
        MOSS_FAIL(RAD_E_INVAL);

    /* ---- the input rows: the image's latents a lane at a time through the embedder, joined with
     * the lanes' text rows into the pass's [text | image] entries */
    m.b_lat  = decl_b(b, nm.f("dit.lat"), RAD_BF16, { NI, C });
    m.b_himg = decl_b(b, nm.f("dit.himg"), RAD_BF16, { NI, D });
    m.b_h    = decl_b(b, nm.f("dit.h"), RAD_BF16, { T, D });
    m.op_randn = rw(b, RAD_OP(b, "randn_lanes",
                              RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                                         RAD_INT("stride", (int64_t)kMaxImageTokens),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_state }, { m.b_state });
    m.op_lgather = rw(b, RAD_OP(b, "lane_gather",
                                RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                                           RAD_INT("stride", (int64_t)kMaxImageTokens),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { m.b_state }, { m.b_lat });
    m.op_imgin = dense_bias(b, nm, "dit.img_in", "transformer.video_embedder", D, C, NI, m.b_lat,
                            m.b_himg, &m.w_imgin, &m.b_imgin, RAD_ACCESS_PER_TOKEN, gx);
    m.op_join = rw(b, RAD_OP(b, "gather_rows2",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_store, m.b_himg }, { m.b_h });
    if (!m.op_randn || !m.op_lgather || !m.op_imgin || !m.op_join) MOSS_FAIL(RAD_E_INVAL);

    /* ---- the blocks */
    m.a_hm.x = decl_b(b, nm.f("dit.hm"), RAD_BF16, { T, D });
    MOSS_TRY(declare_act(b, m, g, m.a_hm, "dit.hm", D));
    m.b_qkv = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { T, 3 * D });
    m.a_attn.x = decl_b(b, nm.f("dit.attn"), RAD_BF16, { T, D });
    MOSS_TRY(declare_act(b, m, g, m.a_attn, "dit.attn", D));
    m.b_ao = decl_b(b, nm.f("dit.ao"), RAD_BF16, { T, D });
    m.b_gu = decl_b(b, nm.f("dit.gate_up"), RAD_BF16, { T, 2 * F });
    m.a_ffn.x = decl_b(b, nm.f("dit.ffn"), RAD_BF16, { T, F });
    MOSS_TRY(declare_act(b, m, g, m.a_ffn, "dit.ffn", F));

    /* The modulated norm, gated by the branch before it when `gated`, into the next linear's
     * input: codes for a quantised weight (rotated int8 ones from rms_mod_had_quant_i8g where a
     * library serves it, Model::norm_i8); the bf16 plane for bf16, and for rotated int8 without
     * it, whose quantiser then runs after it (DitLayer::q_n1, q_n2). */
    m.norm_i8 = m.i8 && !g.w_bf16 && rad_op_declared(b, "rms_mod_had_quant_i8g");
    auto mod_norm = [&](rad_weight w, bool gated) {
        const bool q = (!g.w_bf16 && !m.i8) || m.norm_i8;
        rad_op op = q ? RAD_OP(b, m.norm_i8 ? "rms_mod_had_quant_i8g" : "rms_mod_quant_fp8",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_F64("eps", eps),
                                          RAD_INT("group", m.norm_i8 ? m.a_hm.g8
                                                                     : (int64_t)RAD_FP8_BLOCK),
                                          RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w))
                      : RAD_OP(b, "rms_mod",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_F64("eps", eps),
                                          RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(w));
        if (!op) return op;
        rad_buf rd[3] = { m.b_tmod, m.b_h, m.b_ao };
        rad_buf wq[3] = { m.a_hm.cq(), m.a_hm.cs(), m.b_h };
        rad_buf wb[2] = { m.a_hm.x, m.b_h };
        rad_op_reads(b, op, rd, gated ? 3 : 2);
        if (q) rad_op_writes(b, op, wq, 3);
        else   rad_op_writes(b, op, wb, 2);
        return op;
    };

    const std::vector<double> skip = rad_meta_gets(meta, "pipeline.uncond_skip_layers", nullptr)
                                         ? meta_list(meta, "pipeline.uncond_skip_layers")
                                         : std::vector<double>{ 22 };
    m.dit.resize((size_t)L);
    for (int64_t l = 0; l < L; ++l) {
        DitLayer& B = m.dit[(size_t)l];
        const int li = (int)l;
        const int grp = kGrpDit + 1 + li;
        const char* pre = nm.ckpt("transformer.layers.%d", li);
        const char* dn = nm.f("dit.blk.%d", li);
        for (double s : skip) B.skip_uncond = B.skip_uncond || (int64_t)s == l;
        m.any_skip = m.any_skip || B.skip_uncond;
        B.w_n1 = wcopy(b, nm.f("%s.norm1.weight", dn), nm.ckpt("%s.norm1.weight", pre), RAD_BF16,
                       { D }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_n2 = wcopy(b, nm.f("%s.norm2.weight", dn), nm.ckpt("%s.norm2.weight", pre), RAD_BF16,
                       { D }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_qn = wcopy(b, nm.f("%s.q_norm.weight", dn), nm.ckpt("%s.q_norm.weight", pre), RAD_BF16,
                       { hd }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_kn = wcopy(b, nm.f("%s.k_norm.weight", dn), nm.ckpt("%s.k_norm.weight", pre), RAD_BF16,
                       { hd }, RAD_ACCESS_PER_TOKEN, grp);
        if (!B.w_n1 || !B.w_n2 || !B.w_qn || !B.w_kn) MOSS_FAIL(RAD_E_INVAL);
        B.op_n1 = mod_norm(B.w_n1, l > 0);
        if (m.i8 && !m.norm_i8) MOSS_TRY(B.q_n1.declare(b, g, m.a_hm, D));
        if (l == 0) B.qkv = m.qkv0;
        MOSS_TRY(B.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), 3 * D, D, RAD_SHARD_ROW,
                                   grp_layer(grp),
                                   { nm.ckpt("%s.proj.q.weight", pre), nm.ckpt("%s.proj.k.weight", pre),
                                     nm.ckpt("%s.proj.v.weight", pre) },
                                   m.a_hm, m.b_qkv, 0, { D, D, D }));
        B.op_qkr = qk_rope(b, g, T, theta, B.w_qn, B.w_kn, m.b_qkv);
        B.op_attn = attn_op(b, g, T, m.b_qkv, m.a_attn.x);
        MOSS_TRY(B.q_attn.declare(b, g, m.a_attn, D));
        MOSS_TRY(B.o.declare(b, nm, g, nm.f("%s.attn_output", dn), D, D, RAD_SHARD_COL,
                                 grp_layer(grp), { nm.ckpt("%s.proj.o.weight", pre) }, m.a_attn,
                                 m.b_ao));
        B.op_n2 = mod_norm(B.w_n2, true);
        if (m.i8 && !m.norm_i8) MOSS_TRY(B.q_n2.declare(b, g, m.a_hm, D));
        /* The checkpoint's projection is [up | gate]; `situ` reads [gate | up]. */
        {
            const char* ug = nm.ckpt("%s.proj.ffn_up_gate.weight", pre);
            MOSS_TRY(map_rows(b, nm.f("%s.ffn_gate_up.weight", dn),
                                  { { ug, (int)F, F }, { ug, 0, F } }));
            B.gate_up.mapped = true;
            MOSS_TRY(B.gate_up.declare(b, nm, g, nm.f("%s.ffn_gate_up", dn), 2 * F, D,
                                           RAD_SHARD_ROW, grp_layer(grp), { ug }, m.a_hm, m.b_gu,
                                           0, { F, F }));
        }
        B.gq.situ_gate_cap = 4.0;
        B.gq.situ_up_cap = 25.0;
        MOSS_TRY(B.gq.declare(b, g, m.b_gu, m.a_ffn, F, "silu", 0, true));
        MOSS_TRY(B.down.declare(b, nm, g, nm.f("%s.ffn_down", dn), D, F, RAD_SHARD_COL,
                                    grp_layer(grp), { nm.ckpt("%s.proj.ffn_down.weight", pre) },
                                    m.a_ffn, m.b_ao));
        /* The calibration tap reads each linear's bf16 input: a bf16 container's, the one GPTQ
         * is fitted against. Every pass's rows count, text and image, both guidance entries. */
        if (m.calib && calib_layer_on(li)) {
            B.calib = true;
            MOSS_TRY(B.tap_qkv.declare(b, nm, T, nm.f("%s.attn_qkv", dn), m.a_hm.x, D));
            MOSS_TRY(B.tap_o.declare(b, nm, T, nm.f("%s.attn_output", dn), m.a_attn.x, D));
            MOSS_TRY(B.tap_gu.declare(b, nm, T, nm.f("%s.ffn_gate_up", dn), m.a_hm.x, D));
            MOSS_TRY(B.tap_dn.declare(b, nm, T, nm.f("%s.ffn_down", dn), m.a_ffn.x, F));
        }
        if (!B.op_n1 || !B.op_qkr || !B.op_attn || !B.op_n2) MOSS_FAIL(RAD_E_INVAL);
    }
    m.op_zero = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                             RAD_NOWEIGHTS),
                   {}, { m.b_ao });

    /* ---- the output: the last block's feed-forward gated in, the image's rows picked out, the
     * head's modulated norm and projection, and the sampler's step */
    m.b_hi = decl_b(b, nm.f("dit.h_img"), RAD_BF16, { NI, D });
    m.b_fz = decl_b(b, nm.f("dit.fz"), RAD_BF16, { NI, D });
    m.b_v  = decl_b(b, nm.f("dit.v"), RAD_BF16, { NI, C });
    m.op_g2 = rw(b, RAD_OP(b, "gate_add",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                      RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                           RAD_NOWEIGHTS),
                 { m.b_ao, m.b_tmod, m.b_h }, { m.b_h });
    m.op_gimg = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_h }, { m.b_hi });
    m.w_fn = wcopy(b, nm.f("dit.final.norm.weight"), "transformer.final_norm_video.weight",
                   RAD_BF16, { D }, RAD_ACCESS_PER_TOKEN, gx);
    m.op_fn = rw(b, RAD_OP(b, "rms_mod",
                           RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D), RAD_F64("eps", eps),
                                      RAD_INT("gated", 0), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(m.w_fn)),
                 { m.b_fmod, m.b_hi }, { m.b_hi, m.b_fz });
    m.w_pout = wcopy(b, nm.f("dit.proj_out.weight"), "transformer.final_linear_video.weight",
                     RAD_BF16, { C, D }, RAD_ACCESS_PER_TOKEN, gx);
    if (!m.w_fn || !m.w_pout) MOSS_FAIL(RAD_E_INVAL);
    m.op_pout = rw(b, RAD_OP(b, "gemm_nt",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("N", C), RAD_INT("K", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.w_pout)),
                   { m.b_fz }, { m.b_v });
    m.op_euler = rw(b, RAD_OP(b, "flow_euler",
                              RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                                         RAD_INT("stride", (int64_t)kMaxImageTokens),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_v, m.b_state, m.b_prev }, { m.b_state, m.b_prev });
    if (!(m.op_zero && m.op_g2 && m.op_gimg && m.op_fn && m.op_pout && m.op_euler)) MOSS_FAIL(RAD_E_INVAL);
    return RAD_OK;
}

/* The latent handed to the VAE service: the model's own packed rows, token value c 4 + k latent
 * channel c at pixel k of its 2 x 2, still under the VAE's batch-norm statistics -- the service
 * applies them and unpacks, as ComfyUI's FLUX.2 latent format does. A plain copy into
 * `vdec.lat2`, which the driver reads: chan_affine at unit gain over the rows seen 64 wide (its
 * lists hold at most 64 channels). */
static int declare_decode(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    (void)meta;
    Names& nm = m.nm;
    if (m.C % 64) MOSS_FAIL(RAD_E_UNSUPPORTED);
    for (int k = 0; k < 64; ++k) {
        m.bn_std += k ? " 1" : "1";
        m.bn_mean += k ? " 0" : "0";
    }
    const int64_t NT = kMaxImageTokens;
    m.b_dl2 = decl_b(b, nm.f("vdec.lat2"), RAD_BF16, { NT, m.C }, RAD_BUF_PERSIST);
    m.op_dn = rw(b, RAD_OP(b, "chan_affine",
                           RAD_PARAMS(RAD_RANGE("M", 1, NT * (m.C / 64)), RAD_INT("n", 64),
                                      RAD_STR("mul", m.bn_std.c_str()),
                                      RAD_STR("add", m.bn_mean.c_str()), RAD_STR("mode", "fma"),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_state, m.b_prev }, { m.b_dl2 });
    m.b_img = decl_b(b, nm.f("image_out"), RAD_U8, { NT * 256 * 3 }, RAD_BUF_PERSIST);
    if (!(m.b_dl2 && m.op_dn && m.b_img)) MOSS_FAIL(RAD_E_INVAL);
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) MOSS_FAIL(RAD_E_INVAL);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS) MOSS_FAIL(RAD_E_INVAL);
    /* A sizing declare (RadBuildCtx::shape_probe) runs beside the real one's state and declares
     * into a model of its own. */
    std::unique_ptr<Model> sizing = ctx->shape_probe ? std::make_unique<Model>() : nullptr;
    Model& m = sizing ? *sizing : g_model[ctx->rank];
    m = Model{};
    m.nm = Names(ctx->scope);
    MOSS_TRY(check_format(meta));
    if ((ctx->world_size ? ctx->world_size : 1) != 1) {
        fprintf(stderr, "radiance: mossimage: one rank only\n");
        return RAD_E_UNSUPPORTED;
    }

    /* The container holds no language model, so the typed dimensions are the transformer's. */
    RadModelMeta dm = *meta;
    dm.n_embd    = rad_meta_geti(meta, "transformer.dim", 3072);
    dm.n_head    = rad_meta_geti(meta, "transformer.num_heads", 24);
    dm.n_head_kv = dm.n_head;
    dm.head_dim  = dm.n_embd / dm.n_head;
    dm.n_layers  = rad_meta_geti(meta, "transformer.num_layers", 42);
    dm.n_ff      = rad_meta_geti(meta, "transformer.ffn_dim", 8192);
    dm.n_vocab   = dm.n_vocab > 0 ? dm.n_vocab : 1;
    dm.rms_eps   = 1e-6f;
    dm.rope_theta = (float)rad_meta_getf(meta, "transformer.rope_base", 10000.0);
    const double theta = dm.rope_theta;
    MOSS_TRY(geom_from(m.gd, &dm, ctx, "bf16", RAD_BF16));
    Geom& gd = m.gd;
    if (gd.head_dim % 8 || gd.n_layer >= 1000) return RAD_E_UNSUPPORTED;
    gd.kv_off = 0;
    m.C = rad_meta_geti(meta, "transformer.latent_channels", 128);
    Names& nm = m.nm;

    /* What the container holds for the first block's q|k|v decides bf16 or quantised for every
     * block linear (rad_fp8.h, Geom::w_bf16). */
    {
        const char* pre = "transformer.layers.0";
        MOSS_TRY(m.qkv0.probe(b, nm, gd, "dit.blk.0.attn_qkv",
                                  { nm.ckpt("%s.proj.q.weight", pre), nm.ckpt("%s.proj.k.weight", pre),
                                    nm.ckpt("%s.proj.v.weight", pre) }));
        RadEncoding e{};
        const bool known = weight_enc(b, nm.f("dit.blk.0.attn_qkv.weight"), &e);
        gd.w_bf16 = known && rad_enc_is(&e, "plain");
        /* Or rotated int8 (linear_is_w8h: int8 codes or a narrower IQR form; linear_is_wnh), at
         * IQ8R's 256-column scale group or at 128: the activations then carry the rotated int8
         * pairs their producers write, at the weights' group. */
        m.i8 = known && !gd.w_bf16 && (linear_is_w8h(e) || linear_is_wnh(e));
        m.g8 = m.i8 ? linear_w8h_group(e) : (int64_t)RAD_FP8_BLOCK;
        if (m.i8 && !rad_op_declared(b, "had_quant_act_i8g")) {
            fprintf(stderr, "radiance: mossimage: the block linears are rotated int8 and no loaded "
                            "kernel library declares had_quant_act_i8g, which writes their "
                            "activations\n");
            return RAD_E_UNSUPPORTED;
        }
    }
    /* GPTQ's Hessians are taken from the bf16 model, whose linears read the bf16 planes the taps
     * sum. A sizing declare declares them too: its plan is the real one's at fewer rows. */
    if (calib_dir()) {
        if (!gd.w_bf16) {
            fprintf(stderr, "radiance: mossimage: RADIANCE_CALIB_DIR records the Hessians of a "
                            "bf16 container's block linears; this one is quantised\n");
            return RAD_E_UNSUPPORTED;
        }
        m.calib = true;
        m.tap_live = true;
    }
    m.gt = gd;
    m.gt.w_bf16 = true;
    m.gt.max_tok = m.cond_rows;

    const int64_t lane_rows = (int64_t)kMaxLanes * kMaxImageTokens;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * (int64_t)kMaxLanes * m.cond_rows, gd.n_embd }, RAD_BUF_PERSIST);
    m.b_taps  = decl_b(b, nm.f("te.taps"), RAD_BF16, { m.cond_rows, (int64_t)kTextDim },
                       RAD_BUF_PERSIST);
    if (!m.b_state || !m.b_prev || !m.b_store || !m.b_taps) MOSS_FAIL(RAD_E_INVAL);
    MOSS_TRY(declare_text(b, m, theta));
    MOSS_TRY(declare_dit(b, meta, m, theta));
    MOSS_TRY(declare_decode(b, meta, m));

    RadGeneratorDecl d{};
    d.name = "moss-image";
    d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
    d.tmpl_text = "{prompt}";
    d.tmpl_edit = "{prompt}";
    d.drop_prefix = "";
    d.latent_channels = m.C;
    d.latent_scale = 16;
    d.size_multiple = 16;
    d.pixel_channels = 3;
    d.slot_rows = 1;
    d.max_tokens = kMaxImageTokens;
    d.max_refs = 0;
    d.ref_area = 1;
    d.default_width = rad_meta_geti(meta, "pipeline.default_width", 1024);
    d.default_height = rad_meta_geti(meta, "pipeline.default_height", 1024);
    d.default_steps = rad_meta_geti(meta, "pipeline.default_steps", 50);
    d.shift = rad_meta_getf(meta, "scheduler.shift", 5.0);
    d.dyn_shift = 0;
    d.shift_exp = 1;
    d.base_shift = d.max_shift = 1.0;
    d.base_seq = 256;
    d.max_seq = 4096;
    d.shift_terminal = 0.0;
    /* MOSSImageScheduler ends the unshifted linspace at shift / (num_train_timesteps + shift - 1)
     * = 5/1004, not diffusers' 1/steps, so the last sigma is 25/1024 = 0.0244 at every step
     * count (with 1/steps it was 0.0926 at 50 steps and 0.4167 at 8). The reference's snap of each
     * shifted sigma to the 1/1000 training grid is not reproduced (it moves a sigma by at most
     * 0.0005; upstream measured no visible difference). */
    d.sigma_lower = 5.0 / 1004.0;
    /* The card's scale: uncond + s (cond - uncond). */
    d.cfg_original = 0;
    d.default_cfg = rad_meta_getf(meta, "pipeline.default_cfg", 3.0);
    d.default_negative = "";
    d.max_lanes = kMaxLanes;
    d.image_out = m.b_img;
    d.cond_rows = m.cond_rows;
    d.rope_hw_scale = 1.0;
    /* 2: the centred four-plane layout (core/gen, build_joint_layout). */
    d.rope_text_l = 2;
    MOSS_TRY(rad_declare_generator(b, &d));
    if (ctx->shape_probe) return RAD_OK;
    rad_note(b, "MOSS-Image -- text embedder 2 blocks, DiT %lld blocks (%lld heads, ff %lld), %s "
                "block linears", (long long)gd.n_layer, (long long)gd.n_head, (long long)gd.n_ff,
             gd.w_bf16 ? "bf16" : !m.i8 ? "quantised" : m.g8 == 256 ? "rotated int8 (IQ8R, 256-group)"
                                                                     : "rotated int8");
    return RAD_OK;
}

/* ================================================================== step */
static void bias_issue(RadCtx* c, rad_op op, int64_t rows, rad_buf in, rad_weight w, rad_weight bias,
                       rad_buf out) {
    RAD_ISSUE_N(c, op, rows, brows(in, rows), RAD_W(w), RAD_W(bias), RAD_NONE, brows(out, rows));
}

/* The conditioning: the encoder's rows through the text embedder, into every lane's store at
 * this branch. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gt;
    const int64_t P = G->rows, D = g.n_embd;
    const RadOperand cu = praw(G->seg_cu, RAD_I32, 2);
    const RadOperand pos = praw2(G->rope_f, RAD_F32, 4, P);
    bias_issue(c, m.op_tp, P, m.b_taps, m.w_tp, m.b_tp, m.b_tx);
    for (const TextBlock& B : m.tb) {
        RAD_ISSUE_N(c, B.op_n1, P, brows(m.b_tx, P), RAD_W(B.w_n1), brows(m.b_ta, P));
        bias_issue(c, B.op_qkv, P, m.b_ta, B.w_qkv, B.b_qkv, m.b_tqkv);
        RAD_ISSUE_N(c, B.op_qkr, P, brows(m.b_tqkv, P), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        RAD_ISSUE_N(c, B.op_attn, P, bcol(m.b_tqkv, 0, D, P), bcol(m.b_tqkv, D, D, P),
                    bcol(m.b_tqkv, 2 * D, D, P), cu, brows(m.b_tattn, P));
        bias_issue(c, B.op_o, P, m.b_tattn, B.w_o, B.b_o, m.b_to);
        RAD_ISSUE_N(c, B.op_add1, P, brows(m.b_tx, P), brows(m.b_to, P), brows(m.b_tx, P));
        RAD_ISSUE_N(c, B.op_n2, P, brows(m.b_tx, P), RAD_W(B.w_n2), brows(m.b_ta, P));
        bias_issue(c, B.op_gu, P, m.b_ta, B.w_gu, B.b_gu, m.b_tgu);
        B.gq.step(c, m.b_tgu, P);
        bias_issue(c, B.op_dn, P, m.a_tf.x, B.w_dn, B.b_dn, m.b_to);
        RAD_ISSUE_N(c, B.op_add2, P, brows(m.b_tx, P), brows(m.b_to, P), brows(m.b_tx, P));
    }
    RAD_ISSUE_N(c, m.op_store, P, brows(m.b_tx, P), praw(G->lane, RAD_I32, G->n_lane),
                brow_slice(m.b_store, G->branch * m.cond_rows,
                           2 * (int64_t)kMaxLanes * m.cond_rows - G->branch * m.cond_rows, D));
}

static void initialize_latent(RadCtx* c, const RadBatch* batch, const Model& m) {
    const auto& g = *batch->gen_b;
    const int64_t s = batch->n_seq, lane_rows = int64_t(kMaxLanes) * kMaxImageTokens;
    RAD_ISSUE_N(c, m.op_randn, g.n_img, praw(g.flags, RAD_I32, s), praw(g.seed, RAD_U32, 2 * s),
                praw(g.lane, RAD_I32, s), praw(g.img_cu, RAD_I32, s + 1), brows(m.b_state, lane_rows));
}

/* One denoising step: the entries' modulation, the joint rows, the blocks, and the image rows'
 * output through the sampler. */
static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t N = batch->n_tok, S = batch->n_seq, NI = G->n_img;
    const int64_t D = g.n_embd, L = g.n_layer, W = 6 * D;
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = (int64_t)kMaxLanes * kMaxImageTokens;

    /* The negative branch's entries, by rows: a block it skips leaves them as they were. */
    std::vector<std::pair<int64_t, int64_t>> neg;
    if (m.any_skip && G->entry_h) {
        int64_t at = 0;
        for (int64_t e = 0; e < S; ++e) {
            const int32_t* h = G->entry_h + 4 * e;
            const int64_t rows = (int64_t)h[0] + (int64_t)((h[1] + 15) / 16) * ((h[2] + 15) / 16);
            if (h[3] == 1) neg.push_back({ at, rows });
            at += rows;
        }
        if (at != N) {
            rad_step_fail(c, "mossimage: the pass's entries do not add up to its rows");
            return;
        }
    }

    /* ---- modulation */
    RAD_ISSUE_N(c, m.op_temb, S, praw(G->sigma, RAD_F32, S), brows(m.b_tproj, S));
    bias_issue(c, m.op_t1, S, m.b_tproj, m.w_t1, m.b_t1, m.b_te1);
    RAD_ISSUE_N(c, m.op_tg, S, brows(m.b_te1, S), brows(m.b_te1g, S));
    bias_issue(c, m.op_t2, S, m.b_te1g, m.w_t2, m.b_t2, m.b_temb);
    bias_issue(c, m.op_mod, S, m.b_temb, m.w_mod, m.b_mod, m.b_tmod);
    bias_issue(c, m.op_head, S, m.b_temb, m.w_head, m.b_head, m.b_fmod);

    /* ---- the rows: the images' latents (noise on a first step), the embedder, joined with text */
    initialize_latent(c, batch, m);
    RAD_ISSUE_N(c, m.op_lgather, NI, brows(m.b_state, LR), lanes, icu, brows(m.b_lat, NI));
    bias_issue(c, m.op_imgin, NI, m.b_lat, m.w_imgin, m.b_imgin, m.b_himg);
    RAD_ISSUE_N(c, m.op_join, N, brows(m.b_store, 2 * (int64_t)kMaxLanes * m.cond_rows),
                brows(m.b_himg, NI), praw(G->src, RAD_I32, N), brows(m.b_h, N));

    /* ---- the blocks; the modulation's columns are (shift_a, scale_a), gate_a, (shift_f,
     * scale_f), gate_f, the same for every block */
    const RadOperand pos = praw2(G->rope_f, RAD_F32, 4, N);
    auto mod = [&](int k, int width) { return bcol_at(m.b_tmod, 0, W, k * D, width * D, S); };
    auto zero_neg = [&]() {
        for (const auto& r : neg)
            RAD_ISSUE_N(c, m.op_zero, r.second, brow_slice(m.b_ao, r.first, r.second, D));
    };
    const bool q8 = (!g.w_bf16 && !m.i8) || m.norm_i8;
    for (int64_t l = 0; l < L; ++l) {
        const DitLayer& B = m.dit[(size_t)l];
        const bool skip = B.skip_uncond && !neg.empty();
        if (q8)
            RAD_ISSUE_N(c, B.op_n1, N, l > 0 ? brows(m.b_ao, N) : RAD_NONE,
                        l > 0 ? mod(5, 1) : RAD_NONE, mod(0, 2), RAD_W(B.w_n1), cu,
                        brows(m.b_h, N), brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n1, N, l > 0 ? brows(m.b_ao, N) : RAD_NONE,
                        l > 0 ? mod(5, 1) : RAD_NONE, mod(0, 2), RAD_W(B.w_n1), cu,
                        brows(m.b_h, N), brows(m.a_hm.x, N));
        B.q_n1.step(c, N);
        B.tap_qkv.step(c, m.a_hm.x, N, m.tap_live);
        B.qkv.step(c, m.a_hm, m.b_qkv, N);
        RAD_ISSUE_N(c, B.op_qkr, N, brows(m.b_qkv, N), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkv, 0, D, N), bcol(m.b_qkv, D, D, N),
                    bcol(m.b_qkv, 2 * D, D, N), cu, brows(m.a_attn.x, N));
        B.q_attn.step(c, N);
        B.tap_o.step(c, m.a_attn.x, N, m.tap_live);
        B.o.step(c, m.a_attn, m.b_ao, N);
        if (skip) zero_neg();
        if (q8)
            RAD_ISSUE_N(c, B.op_n2, N, brows(m.b_ao, N), mod(2, 1), mod(3, 2), RAD_W(B.w_n2), cu,
                        brows(m.b_h, N), brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n2, N, brows(m.b_ao, N), mod(2, 1), mod(3, 2), RAD_W(B.w_n2), cu,
                        brows(m.b_h, N), brows(m.a_hm.x, N));
        B.q_n2.step(c, N);
        B.tap_gu.step(c, m.a_hm.x, N, m.tap_live);
        B.gate_up.step(c, m.a_hm, m.b_gu, N);
        B.gq.step(c, m.b_gu, N);
        B.tap_dn.step(c, m.a_ffn.x, N, m.tap_live);
        B.down.step(c, m.a_ffn, m.b_ao, N);
        if (skip) zero_neg();
    }
    /* ---- the last block's feed-forward gated in, the image rows out, the head */
    RAD_ISSUE_N(c, m.op_g2, N, brows(m.b_ao, N), mod(5, 1), cu, brows(m.b_h, N));
    RAD_ISSUE_N(c, m.op_gimg, NI, brows(m.b_h, N), praw(G->img_rows, RAD_I32, NI),
                brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_fn, NI, RAD_NONE, RAD_NONE, brows(m.b_fmod, S), RAD_W(m.w_fn), icu,
                brows(m.b_hi, NI), brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), brows(m.b_v, NI));
    RAD_ISSUE_N(c, m.op_euler, NI, brows(m.b_v, NI), praw(G->sigma, RAD_F32, S),
                praw(G->sigma_next, RAD_F32, S), praw(G->cfg, RAD_F32, S),
                praw(G->pair, RAD_I32, S), lanes, praw(G->flags, RAD_I32, S),
                praw(G->seed, RAD_U32, 2 * S), icu, RAD_NONE, RAD_NONE, brows(m.b_state, LR),
                brows(m.b_prev, LR), praw(G->sigma_prev, RAD_F32, S),
                praw(G->sampler, RAD_I32, S), praw(G->step, RAD_I32, S));

    /* The tap's rows, and its files once they reach RADIANCE_CALIB_TOKENS: one per linear,
     * gram.r0.dit.blk.<l>.<linear>.bin, which a recipe's `gptq calib=DIR` reads for
     * dit.blk.<l>.<linear>.weight. */
    if (m.calib && m.tap_live) {
        m.calib_rows += N;
        if (m.calib_rows >= calib_target()) {
            bool ok = true;
            int n = 0;
            for (int64_t l = 0; l < L; ++l) {
                const DitLayer& B = m.dit[(size_t)l];
                if (!B.calib) continue;
                const std::pair<const CalibTap*, const char*> taps[] = {
                    { &B.tap_qkv, "attn_qkv" }, { &B.tap_o, "attn_output" },
                    { &B.tap_gu, "ffn_gate_up" }, { &B.tap_dn, "ffn_down" } };
                for (const auto& t : taps) {
                    char stem[64];
                    std::snprintf(stem, sizeof stem, "dit.blk.%d.%s", (int)l, t.second);
                    ok = calib_write(c, t.first->h, t.first->K, m.calib_rows, stem, 0) && ok;
                }
                ++n;
            }
            m.tap_live = false;
            fprintf(stderr, "radiance: mossimage: wrote the Hessians of %d block(s) after %lld rows "
                            "to %s%s\n", n, m.calib_rows, calib_dir(), ok ? "" : ", with errors");
        }
    }
}

/* One image's latent copied to `vdec.lat2`, which the driver reads for the VAE service. */
static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = (G->dec_height + 15) / 16, Wt = (G->dec_width + 15) / 16, n = H * Wt;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    const int64_t r64 = n * (m.C / 64);
    const char* from = (const char*)rad_buf_ptr(c, src) +
                       (int64_t)G->dec_lane * kMaxImageTokens * m.C * (int64_t)sizeof(uint16_t);
    RAD_ISSUE_N(c, m.op_dn, r64, RAD_P_T2(from, RAD_BF16, r64, 64),
                RAD_P_T2(rad_buf_ptr(c, m.b_dl2), RAD_BF16, r64, 64));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_rank(c)];
    if (!batch->gen || !batch->gen_b) {
        rad_step_fail(c, "mossimage is an image generator and runs generator passes only");
        return;
    }
    switch (batch->gen) {
    case RAD_GEN_PASS_COND:       step_cond(c, batch, m); return;
    case RAD_GEN_PASS_DENOISE:    step_denoise(c, batch, m); return;
    case RAD_GEN_PASS_INITIALIZE: initialize_latent(c, batch, m); return;
    case RAD_GEN_PASS_DECODE:     step_decode(c, batch, m); return;
    default: rad_step_fail(c, "mossimage: a generator pass of a kind this plugin does not know");
    }
}

/* ================================================================== the probe */
/* The rows a pass carries: one image at the largest size with guidance, its text both ways. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) MOSS_FAIL(RAD_E_INVAL);
    out->gen_rows = 2 * ((int64_t)kMaxImageTokens + kCondRows);
    out->gen_patches = 0;
    out->shape_probe_ok = 1;
    return RAD_OK;
}

}  /* namespace mossimage */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(mossimage)
RAD_ARCH_PLUGIN(mossimage, "mossimage", "", "0.1.0",
                "MOSS-Image: Qwen3.5-9B states through a two-block text embedder and a 4.8B "
                "single-stream diffusion transformer over the joint text and image; bf16, block-fp8, "
                "MXFP4, M2XFP4 or rotated int8 block linears; the encoder and FLUX.2's VAE are "
                "external")
#endif
