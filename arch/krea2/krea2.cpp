/* krea2 -- Krea 2 (Raw and Turbo): text to an RGB image.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (diffusers' Krea2Pipeline):
 *
 *   Conditioning network: the language model of Qwen3-VL-4B over the prompt in Qwen-Image's
 *   template. The generator reads twelve of its hidden states per token (after layers 1, 4, ...,
 *   34, before any final norm) and drops the template's fixed system turn.
 *
 *   Denoiser: a 12.9B single-stream diffusion transformer. A small text-fusion transformer first
 *   turns each token's twelve tapped states into one row: two blocks attending across the twelve
 *   (a token's taps are twelve consecutive rows here), a learned Linear(12, 1) over them
 *   (`mix_rows`), two blocks attending across the tokens, then `txt_in` to the DiT's width. The
 *   28 blocks run over one joint sequence, the text and then the image, every row of it modulated
 *   by the step's timestep: `h += gate1 attn(norm1(h)(1 + scale1) + shift1)`, `h += gate2
 *   mlp(norm2(h)(1 + scale2) + shift2)`, where the six modulation rows are one projection of the
 *   timestep embedding shared by every block plus a learned table of each block's own
 *   (`table_add`), gates without tanh. Attention is grouped (48 query heads, 12 key heads) with a
 *   sigmoid output gate, q/k RMS norms and a three-axis rotary (text at the origin, an image token
 *   at (0, row, column)). Every RMS norm is zero-centred, its gain 1 + w in f32.
 *
 *   Since the text rows change with the step, nothing is cached: the conditioning pass leaves the
 *   text rows `txt_in` makes in each lane's store, and every denoising step runs them with the
 *   image (the core's JOINT_STEP layout, abi/rad_builder.h).
 *
 *   Decoder: Qwen-Image's VAE (Wan 2.1's, its causal 3-D convolutions on one frame), 16 latent
 *   channels at 8x; a latent token is 2 x 2 of its pixels (64 values), so 16 pixels a token side.
 *
 * Raw samples 28 steps with guidance 4.5 in the card's terms (cond + 4.5 (cond - uncond), an
 * empty negative prompt) on a resolution-shifted schedule; Turbo 8 steps without guidance at a
 * fixed shift. Both come from the container's scheduler configuration and pipeline name.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * One plugin serves bf16, block-fp8, MXFP4 and rotated int8 containers: every linear of the
 * language model, of the text fusion and of the DiT's blocks is a LinearFP8 (rad_fp8.h), bf16
 * throughout when the first DiT projection is plain. txt_in, img_in, the timestep MLP and
 * modulation, the final layer and the VAE stay bf16.
 *
 * Rotated int8 (i8 codes in the 128-wide Hadamard domain, libquant's `transform=fwht128`) is read
 * off the first DiT projection like the others (Model::i8), at either scale grid: a bf16 scale per
 * [1 x 128], or IQ8R's u8 per [1 x 256] under a bf16 scale a row (Model::g8 256, libr4d's
 * gemm_iq8r rows, one fold per 256 of K). The linears are then gemm_nt_q at i8a8h, and every
 * activation they read carries int8 codes of the rotated row with an f32 scale per (token, g8) in
 * place of the E4M3 pair, written by its producer: the SwiGLU's gated_had_quant_i8g, the attention
 * gate's gate_had_quant_i8g where a library serves it (sigmoid, mul and had_quant_act_i8g where
 * not), the DiT's modulated norms' rms_mod_had_quant_i8g where a library serves it (rms_mod and
 * had_quant_act_i8g where not), and had_quant_act_i8g after the fusion's norms. A reader kept at
 * the other grid (the fusion's down projection, at 128 in a 256 container) sets its producer's.
 * The narrower IQR forms (krea-2-turbo-comfy-iq4r-l.recipe's computed trellis under one f32 scale
 * a row, or a bf16 one a 128) are the 128 grid's: LinearFP8 keeps their codes narrow and declares
 * the same gemm_nt_q at i8a8h, which libr4d's gemm_iqr rows serve.
 *
 * ============================== TENSOR PARALLEL ==============================
 *
 * The language model, the text fusion and the DiT blocks split by heads and feed-forward width,
 * an all-reduce after each output projection; everything else is replicated. The decoder splits
 * by rows after its mid-block, as Qwen-Image 2.1's does (rad_vae2d.h).
 */
#include <arch/rad_arch.h>
#include "rad_krea_rebalance.h"
#include <arch/rad_fp8.h>
#include <arch/rad_vae2d.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace krea2 {

using namespace rad::arch;

/* ================================================================== the model's constants */
/* The largest image: 2048 x 2048 pixels, 16384 latent tokens. 1024 x 1024 is the default. */
enum { kMaxImageTokens = 16384 };
/* The longest conditioning in rows: the pipeline's max_sequence_length. The prompt the language
 * model reads is that plus the template's system turn, at most kTeRows. */
enum { kCondRows = 512, kTeRows = kCondRows + 64 };
/* A square 768-pixel Qwen3-VL image occupies 24x24 merged tokens by itself. */
enum { kEditCondRows = 1536, kMaxEditImageTokens = (1536 / 16) * (1536 / 16) };
/* The pipelines one set of weights serves (`pipeline.modes`, a declaration each in that order;
 * without the key, the one `pipeline.identity_edit` / `pipeline.kroma_enhance` name):
 *   generate       text to image
 *   identity_edit  Krea 2 identity edit: the picture to edit (or a scene and a person) as reference
 *                  rows with an attention bias, 1536 conditioning rows, ComfyUI's Flux schedule
 *   enhance        Kroma 0.3 enhancement: the source's latent as the start, circular patches
 * They differ in the conditioning bound, the timestep's rounding, the attention op, the sampler's
 * step and the decoder; the rest is shared, so one process holds the weights once. */
enum { kModeGenerate = 0, kModeEdit = 1, kModeEnhance = 2, kNModes = 3 };
static const char* const kModeNames[kNModes] = { "generate", "identity_edit", "enhance" };

/* The modes the container's metadata asks for, in order; empty with an unknown or repeated one. */
static std::vector<int> modes_of(const RadModelMeta* meta, bool* listed) {
    std::vector<int> out;
    const std::string list = rad_meta_gets(meta, "pipeline.modes", "");
    *listed = !list.empty();
    if (list.empty()) {
        out.push_back(rad_meta_geti(meta, "pipeline.identity_edit", 0) ? kModeEdit
                      : rad_meta_geti(meta, "pipeline.kroma_enhance", 0) ? kModeEnhance
                                                                         : kModeGenerate);
        return out;
    }
    size_t at = 0;
    while (at < list.size()) {
        const size_t end = list.find_first_of(", ", at);
        const std::string w = list.substr(at, end == std::string::npos ? std::string::npos : end - at);
        at = end == std::string::npos ? list.size() : end + 1;
        if (w.empty()) continue;
        int k = -1;
        for (int i = 0; i < kNModes; ++i) if (w == kModeNames[i]) k = i;
        if (k < 0 || std::find(out.begin(), out.end(), k) != out.end()) return {};
        out.push_back(k);
    }
    return out;
}

/* Images in flight, and so the lanes of latent state. */
enum { kMaxLanes = 8 };
/* The language model's hidden states the generator reads: hidden_states[i] for these i, the
 * output of layer i - 1. Layers past the last tap are not run. */
static const int kTaps[] = { 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 };
enum { kNTaps = 12 };

/* The rebalance presets a request may ask for (`rebalance`, RAD_GEN_COND_REBALANCE with the row in
 * RAD_GEN_COND_REBALANCE_PRESET): every tap times a fixed gain before the text fusion.
 *   legacy    ComfyUI's ConditioningKrea2Rebalance (nova452) at its defaults -- multiplier 4 times
 *             the per-layer weights 1, 1, 1, 1, 1, 1, 1, 2.5, 5, 1.1, 4, 1, about 9x the taps' RMS.
 *   balanced, detail, subtle
 *             comfyui-krea2-conditioning's presets (huwhitememes) with renormalize on, multiplier 1:
 *             the weights times s = sqrt(sum m_t / sum w_t^2 m_t), m_t the mean square of tap t over
 *             the prompt's rows. The node measures s per prompt; here it is a constant, m_t averaged
 *             over twenty prompts through krea/Krea-2-Turbo's text encoder
 *             (scripts/krea2_rebalance_calib.py), and per prompt s stayed within 1.7 % of it.
 * A preset row the plugin does not know scales nothing: the plain model. */
enum { kNPresets = 4 };
static constexpr auto& kRebalance = RAD_KREA_REBALANCE;

static const char* kSysPrompt =
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:";

/* ================================================================== the model */
struct TeLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    LinearFP8  qkv{}, o{}, gate_up{}, down{};
    QuantFP8   q_h{}, q_attn{}, q_h2{};
    GateQuantFP8 gq{};
    rad_op     op_n1 = 0, op_qkr = 0, op_attn = 0, op_ar1 = 0, op_add1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_add2 = 0, op_tap = 0;
    rad_op     op_gain[kNPresets] = {};   /* the tap's rebalance gain into te.h2, a preset each */
    rad_op     op_tap_g = 0;  /* the scatter from te.h2, when rebalanced */
    int        tap = -1;      /* this layer's output is tap `tap`, or none */
};

/* A text-fusion block: pre-norm attention (q/k norms, no rotary, sigmoid output gate) and a
 * SwiGLU, each added back to its residual `x`. */
struct FuseBlock {
    rad_buf    x = 0;
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0;
    LinearFP8  qkv{}, gate{}, o{}, gate_up{}, down{};
    QuantFP8   q_h{}, q_h2{}, q_attn{};
    GateQuantFP8 gq{};
    rad_op     op_n1 = 0, op_qkn = 0, op_attn = 0, op_gq = 0, op_sig = 0, op_ar1 = 0, op_add1 = 0;
    bool       gq_tok = false;   /* op_gq's rows are tokens (out_gate) */
    rad_op     op_n2 = 0, op_ar2 = 0, op_add2 = 0;
    /* The GPTQ calibration (RADIANCE_CALIB_DIR): the Gram of each linear's bf16 input; the
     * attention gate reads q|k|v's. */
    CalibTap   tap_qkv{}, tap_o{}, tap_gu{}, tap_dn{};
};

struct DitLayer {
    rad_weight w_n1 = 0, w_n2 = 0, w_qn = 0, w_kn = 0, w_tab = 0;
    rad_op     op_tab = 0;    /* the shared modulation plus this block's table, into its columns */
    LinearFP8  qkv{}, gate{}, o{}, gate_up{}, down{};
    QuantFP8   q_attn{};
    /* Rotated int8 (Model::i8): the modulated norms' quantisers over their bf16 planes. */
    QuantFP8   q_n1{}, q_n2{};
    GateQuantFP8 gq{};
    rad_op     op_n1 = 0, op_n2 = 0, op_qkr = 0, op_attn = 0, op_gq = 0, op_sig = 0;
    bool       gq_tok = false;   /* op_gq's rows are tokens (out_gate) */
    rad_op     op_ar1 = 0, op_ar2 = 0;
    rad_op     op_attn_ref = 0;   /* the identity edit's, with the reference bias */
    /* The GPTQ calibration, as FuseBlock's. */
    CalibTap   tap_qkv{}, tap_o{}, tap_gu{}, tap_dn{};
};

/* Weight groups (movement units) by network. */
enum : int {
    kGrpFuse  = 1000,   /* the text fusion's blocks, kGrpFuse + i */
    kGrpTxtIn = 1100,
    kGrpVaeDec = 1200,
    kGrpDit   = 2000,   /* the DiT's model-level weights; its blocks kGrpDit + 1.. */
};

struct Model {
    Names nm{""};
    Geom  gt{}, gf{}, gd{};    /* the language model's, the text fusion's and the DiT's geometry */
    /* The modes served, in declaration order; identity_edit, kroma_enhance and generate say
     * whether each is among them (its ops are declared). */
    bool  turbo = false, external_aux = false, identity_edit = false, kroma_enhance = false;
    /* --image-decode local: the conditioning stays external and text to image decodes here, with
     * the decoder the container carries (`pipeline.local_vae`). `dec_up` 2 is a decoder whose
     * head writes 12 channels, a 2 x 2 pixel shuffle of RGB at twice the size
     * (`vae.decode_upscale`, the Wan 2.1 upscale2x finetune). */
    bool  local_vae = false;
    int   dec_up = 1;
    bool  generate = false, multi = false;
    std::vector<int> modes;
    bool  comfy_source = false;
    /* The linears are rotated int8 (i8a8h), read off qkv0's encoding: every quantised
     * activation is then an int8 pair of the rotated row (ActFP8::q8_fed, q8_rot), with one scale
     * per (token, g8): 128, or 256 for IQ8R's two-level grid (linear_w8h_group). */
    bool  i8 = false;
    int64_t g8 = RAD_FP8_BLOCK;
    /* Where a library serves rms_mod_had_quant_i8g, a DiT block's modulated norms write the
     * rotated int8 codes in their own pass (no q_n1, q_n2). */
    bool  norm_i8 = false;
    /* The GPTQ calibration tap (RADIANCE_CALIB_DIR over a bf16 container): on while `tap_live`,
     * over the DiT blocks RADIANCE_CALIB_LAYERS names, and the layer-wise fusion blocks in the run
     * that names block 0 (a mutable count: step() reads the model const). */
    bool  calib = false;
    mutable bool tap_live = false;
    mutable long long calib_rows = 0;
    const char* source(const char* diffusers, const char* comfy) const {
        return comfy_source ? comfy : diffusers;
    }
    int64_t cond_rows = kCondRows;
    std::string te_pre;        /* the language model's tensor prefix */

    /* ---- the language model */
    rad_weight w_tok = 0;
    rad_op  op_embed = 0, op_iota = 0;
    rad_buf b_tx = 0, b_tkv = 0, b_th2 = 0, b_tgu = 0, b_tidx = 0;
    ActFP8  a_th{}, a_tattn{}, a_tffn{};
    std::vector<TeLayer> te;
    rad_buf b_taps = 0;        /* [T * 12, n_embd]: token t's tap i at row 12 t + i */
    std::string tap_mul[kNPresets][kNTaps];   /* chan_affine's `mul` for each preset's tap gain */
    std::string tap_add;           /* chan_affine's `add`: zeros */

    /* ---- the text fusion: the layer-wise blocks over the taps themselves, the refiner blocks
     * over the mixed rows `b_ft` */
    rad_buf b_fqkv = 0, b_fg = 0, b_fo = 0, b_fgu = 0, b_fcu = 0;
    ActFP8  a_fh{}, a_fattn{}, a_fffn{};
    rad_op  op_fcu = 0, op_mix = 0;
    rad_weight w_mix = 0;
    std::vector<FuseBlock> lw, rf;   /* the layer-wise and the refiner blocks */
    rad_buf b_ft = 0;          /* [T, n_embd] the mixed rows, the refiner's residual */

    /* ---- txt_in: zero-centred RMSNorm, a linear, gelu_tanh, a linear, into the lanes */
    rad_weight w_txn = 0, w_tx1 = 0, b_tx1 = 0, w_tx2 = 0, b_tx2 = 0;
    rad_op  op_txn = 0, op_tx1 = 0, op_txg = 0, op_tx2 = 0, op_store = 0;
    rad_buf b_txa = 0, b_txb = 0, b_txt = 0;

    /* ---- the timestep: embedding, MLP, the shared modulation and every block's tables */
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0, w_mod = 0, b_mod = 0, w_ftab = 0;
    rad_op  op_temb = 0, op_t1 = 0, op_tg = 0, op_t2 = 0, op_tg2 = 0, op_mod = 0, op_ftab = 0;
    rad_op  op_temb0 = 0;      /* the identity edit's timestep, unrounded */
    rad_buf b_tproj = 0, b_te1 = 0, b_te1g = 0, b_temb = 0, b_tembg = 0, b_tmod = 0, b_mods = 0,
            b_fmod = 0;

    /* ---- the DiT */
    int64_t C = 64;            /* latent channels a token */
    rad_weight w_imgin = 0, b_imgin = 0;
    rad_op  op_randn = 0, op_lgather = 0, op_imgin = 0, op_join = 0, op_g2 = 0, op_gimg = 0;
    rad_op  op_refin = 0;
    rad_buf b_refin = 0;
    rad_buf b_lat = 0, b_himg = 0, b_h = 0, b_qkv = 0, b_g = 0, b_ao = 0, b_gu = 0, b_hi = 0;
    ActFP8  a_hm{}, a_attn{}, a_ffn{};
    std::vector<DitLayer> dit;
    LinearFP8 qkv0{};
    rad_weight w_fn = 0, w_pout = 0, b_pout = 0;
    rad_op  op_fn = 0, op_pout = 0, op_euler = 0;
    rad_op  op_euler_patch = 0, op_euler_circ = 0;   /* the identity edit's, the enhancement's */
    rad_buf b_fz = 0, b_v = 0;

    /* ---- the per-image state and the conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_store = 0;

    /* ---- the VAE */
    Vae     dec{};
    VImg    dec_out{};
    rad_buf b_dl = 0, b_dl2 = 0, b_decin = 0, b_cu4 = 0, b_img = 0, b_rgbf = 0;
    rad_op  op_dinv = 0, op_dadd = 0, op_dzero = 0, op_unpack = 0, op_cu4 = 0, op_rgb = 0;
    rad_op  op_bands = 0, op_rgb_bands = 0;
    std::string inv_std, mean, ones, zeros;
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

// The denoiser and both kinds of text fusion block share the same weight names.
struct BlockSource {
    const char *n1, *n2, *qn, *kn, *q, *k, *v, *out, *attn_gate, *gate, *up, *down;
};

static const BlockSource& block_source(const Model& m) {
    static constexpr BlockSource diffusers = {
        "norm1.weight", "norm2.weight", "attn.norm_q.weight", "attn.norm_k.weight",
        "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
        "attn.to_gate.weight", "ff.gate.weight", "ff.up.weight", "ff.down.weight",
    };
    static constexpr BlockSource comfy = {
        "prenorm.scale", "postnorm.scale", "attn.qknorm.qnorm.scale", "attn.qknorm.knorm.scale",
        "attn.wq.weight", "attn.wk.weight", "attn.wv.weight", "attn.wo.weight",
        "attn.gate.weight", "mlp.gate.weight", "mlp.up.weight", "mlp.down.weight",
    };
    return m.comfy_source ? comfy : diffusers;
}

/* A bf16 linear with a bias, read whole on every rank. */
static rad_op dense_bias(RadBuilder* b, Names& nm, const char* dn, const char* src, int64_t N,
                         int64_t K, int64_t rows, rad_buf in, rad_buf out, rad_weight* w,
                         rad_weight* bias, int access, int group) {
    *w = wcopy(b, nm.f("%s.weight", dn), nm.ckpt("%s.weight", src), RAD_BF16, { N, K }, access,
               group);
    *bias = wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_BF16, { N }, access, group);
    if (!*w || !*bias) return 0;
    return rw(b, RAD_OP(b, "gemm_nt_bias",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(*w, *bias)),
              { in }, { out });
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

static rad_op all_reduce(RadBuilder* b, const Geom& g, rad_buf x, int64_t rows) {
    if (g.world <= 1) return 0;
    return rw(b, RAD_OP(b, "all_reduce",
                        RAD_PARAMS(RAD_INT("world_size", g.world),
                                   RAD_RANGE("numel", g.n_embd, rows * g.n_embd),
                                   RAD_STR("dtype", "bf16"), RAD_INT("exact", g.wire_exact),
                                   RAD_INT("min_bytes", g.wire_min_bytes)),
                        RAD_NOWEIGHTS),
              { x }, { x });
}

/* A zero-centred RMSNorm (gain 1 + w in f32, the norm and gain rounded once): rmsnorm's
 * `wadd`. */
static rad_op zc_norm(RadBuilder* b, int64_t rows, int64_t n, double eps, rad_weight w,
                      rad_buf x, rad_buf y) {
    return rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("eps", eps),
                                   RAD_STR("dtype", "bf16"), RAD_F64("wadd", 1.0)),
                        RAD_WEIGHTS(w)),
              { x }, { y });
}

/* The attention's sigmoid output gate: `gate_quant_fp8` (gate, multiply and the out projection's
 * quantiser in one pass) over fp8 linears, its rotating int8 twin `gate_had_quant_i8g` over
 * rotated int8 ones, or `sigmoid` then `mul` over bf16 ones and wherever no
 * loaded library declares the fused op (the out projection's quantiser then runs on its own).
 * Rows are (token, head) pairs of `head_dim` columns, one 128-wide rotation and scale a row; at
 * IQ8R's 256 group, whose scale spans two heads, a row is a token (`*tok_rows` says so).
 * Returns the gate op; `sig` is the pair's sigmoid, written into `g` itself. */
static rad_op out_gate(RadBuilder* b, const Geom& g, int64_t rows, int64_t width, rad_buf gate,
                       const ActFP8& attn, rad_op* sig, bool* tok_rows) {
    const int64_t hd = g.head_dim;
    const bool rot = !g.w_bf16 && attn.q8_fed && attn.q8_rot;
    *tok_rows = false;
    if (rot && attn.g8 != RAD_FP8_BLOCK) {
        if (width % attn.g8 || !rad_op_declared(b, "gate_had_quant_i8g")) {
            *sig = rw(b, RAD_OP(b, "sigmoid",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { gate }, { gate });
            return rw(b, RAD_OP(b, "mul",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS),
                      { attn.x, gate }, { attn.x });
        }
        *sig = 0;
        *tok_rows = true;
        return rw(b, RAD_OP(b, "gate_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                       RAD_INT("group", attn.g8), RAD_STR("dtype", "bf16"),
                                       RAD_STR("act", "sigmoid")),
                            RAD_NOWEIGHTS),
                  { gate, attn.x }, { attn.cq(), attn.cs(), attn.x });
    }
    if (rot && hd == RAD_FP8_BLOCK && rad_op_declared(b, "gate_had_quant_i8g")) {
        *sig = 0;
        return rw(b, RAD_OP(b, "gate_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows * (width / hd)), RAD_INT("n", hd),
                                       RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "bf16"),
                                       RAD_STR("act", "sigmoid")),
                            RAD_NOWEIGHTS),
                  { gate, attn.x }, { attn.cq(), attn.cs(), attn.x });
    }
    if (g.w_bf16 || rot || !rad_op_declared(b, "gate_quant_fp8")) {
        *sig = rw(b, RAD_OP(b, "sigmoid",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { gate }, { gate });
        return rw(b, RAD_OP(b, "mul",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", width),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { attn.x, gate }, { attn.x });
    }
    *sig = 0;
    return rw(b, RAD_OP(b, "gate_quant_fp8",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows * (width / hd)), RAD_INT("n", hd),
                                   RAD_INT("group", RAD_FP8_BLOCK), RAD_STR("dtype", "bf16"),
                                   RAD_STR("act", "sigmoid")),
                        RAD_NOWEIGHTS),
              { gate, attn.x }, { attn.cq(), attn.cs(), attn.x });
}

/* An activation's code pair: E4M3 for block-fp8 and MXFP4 linears; for rotated int8 ones the
 * int8 pair of the rotated row, which its producer writes (q8_fed, q8_rot) and no linear
 * quantises again, one scale per (row, `group`) (Model::g8 when 0). Nothing for bf16 linears. */
static int declare_act(RadBuilder* b, Model& m, const Geom& g, ActFP8& a, const char* name,
                       int64_t n, int64_t rows = 0, int64_t group = 0) {
    if (m.i8 && !g.w_bf16) {
        a.q8_fed = a.q8_rot = true;
        return a.declare_qs(b, m.nm, g, name, n, rows, true, false, group > 0 ? group : m.g8);
    }
    return a.declare_qs(b, m.nm, g, name, n, rows);
}

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strncmp(arch, "Krea2", 5) != 0) {
        fprintf(stderr, "radiance: krea2: the container's pipeline is '%s', not Krea 2's\n", arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.num_text_layers", kNTaps) != kNTaps ||
        rad_meta_geti(meta, "vae.z_dim", 16) != 16 ||
        rad_meta_geti(meta, "transformer.in_channels", 64) != 64) {
        fprintf(stderr, "radiance: krea2: the DiT must read twelve tapped layers and 64-value "
                        "tokens of a 16-channel VAE\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ================================================================== adapter key names */
/* LoRA files for Krea 2 name the DiT and the text fusion by the reference code's modules
 * (krea-ai/krea-2 mmdit.py): `blocks.N.attn.wq`, `txtfusion.refiner_blocks.N.mlp.up`, `tproj.1`;
 * the container keeps diffusers' names. The language model takes no adapters. */
static int declare_lora_names(RadBuilder* b, const Model& m) {
    std::vector<LoraName> n;
    auto alias = [&](const std::string& comfy, const std::string& diffusers) {
        n.push_back(m.comfy_source ? LoraName{diffusers, comfy} : LoraName{comfy, diffusers});
    };
    static const char* const kInner[][2] = {
        { "attn.wq", "attn.to_q" },   { "attn.wk", "attn.to_k" },  { "attn.wv", "attn.to_v" },
        { "attn.wo", "attn.to_out.0" }, { "attn.gate", "attn.to_gate" },
        { "mlp.gate", "ff.gate" },    { "mlp.up", "ff.up" },       { "mlp.down", "ff.down" },
    };
    static const char* const kBlocks[][2] = {
        { "blocks.#.", "transformer_blocks.#." },
        { "txtfusion.layerwise_blocks.#.", "text_fusion.layerwise_blocks.#." },
        { "txtfusion.refiner_blocks.#.", "text_fusion.refiner_blocks.#." },
    };
    for (const auto& bl : kBlocks)
        for (const auto& in : kInner)
            alias(std::string(bl[0]) + in[0], std::string(bl[1]) + in[1]);
    alias("txtfusion.projector", "text_fusion.projector");
    alias("txtmlp.1", "txt_in.linear_1");
    alias("txtmlp.3", "txt_in.linear_2");
    alias("first", "img_in");
    if (m.comfy_source) alias("last.linear", "final_layer.linear");
    n.push_back({ "last_linear", m.source("final_layer.linear", "last.linear") });
    alias("tmlp.0", "time_embed.linear_1");
    alias("tmlp.2", "time_embed.linear_2");
    alias("tproj.1", "time_mod_proj");
    return lora_names(b, "transformer.", kLoraDiffusionSpellings, n);
}

/* ================================================================== declare */
static int declare_te(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = kTeRows;   /* the prompt with its system turn */
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const char* pre = m.te_pre.c_str();

    RAD_ARCH_TRY(map_copy(b, nm.f("te.token_embd.weight"), nm.ckpt("%s.embed_tokens.weight", pre)));
    m.w_tok = decl_w(b, nm.f("te.token_embd.weight"), RAD_BF16, { g.n_vocab_all, g.n_embd },
                     RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
    m.b_tx   = decl_b(b, nm.f("te.x"), RAD_BF16, { T, g.n_embd });
    m.a_th.x = decl_b(b, nm.f("te.h"), RAD_BF16, { T, g.n_embd });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_th, "te.h", g.n_embd, T));
    m.b_tkv  = decl_b(b, nm.f("te.qkv"), RAD_BF16, { T, q_dim + 2 * kv_dim });
    m.a_tattn.x = decl_b(b, nm.f("te.attn"), RAD_BF16, { T, q_dim });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_tattn, "te.attn", q_dim, T));
    m.b_th2  = decl_b(b, nm.f("te.h2"), RAD_BF16, { T, g.n_embd });
    m.b_tgu  = decl_b(b, nm.f("te.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    m.a_tffn.x = decl_b(b, nm.f("te.ffn"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_tffn, "te.ffn", g.n_ff, T));
    m.b_taps = decl_b(b, nm.f("te.taps"), RAD_BF16, { (int64_t)kTeRows * kNTaps, g.n_embd });
    m.b_tidx = decl_b(b, nm.f("te.tap_idx"), RAD_I32, { T });

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", g.n_embd),
                                         RAD_INT("n_vocab", g.n_vocab_all), RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", 0)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_tx });
    /* Row 12 t of the taps for token t; a tap i is scattered at row offset i. */
    m.op_iota = rw(b, RAD_OP(b, "iota",
                             RAD_PARAMS(RAD_RANGE("M", 1, kTeRows), RAD_INT("start", 0),
                                        RAD_INT("step", kNTaps)),
                             RAD_NOWEIGHTS),
                   {}, { m.b_tidx });

    const std::vector<double> sec = meta_list(meta, "text_config.rope_scaling.mrope_section");
    char sections[48];
    if (sec.size() == 3)
        std::snprintf(sections, sizeof sections, "%d %d %d", (int)sec[0], (int)sec[1], (int)sec[2]);
    else
        std::snprintf(sections, sizeof sections, "24 20 20");

    /* The rebalance gains, as chan_affine lists: the tap's row seen as rows of 64 channels. The
     * scaled copy goes through te.h2, free between a layer's add and the next layer's projections,
     * so the residual stream itself is never scaled. */
    enum { kGainCh = 64 };
    if (g.n_embd % kGainCh) {
        fprintf(stderr, "radiance: krea2: the text encoder's hidden size %lld is not a multiple of "
                "%d, the rows the rebalance gains are applied in\n", (long long)g.n_embd,
                (int)kGainCh);
        return RAD_E_UNSUPPORTED;
    }
    for (int p = 0; p < kNPresets; ++p)
        for (int t = 0; t < kNTaps; ++t) {
            char v[32];
            std::snprintf(v, sizeof v, "%.9g", kRebalance[p][t]);
            std::string& s = m.tap_mul[p][t];
            s.clear();
            for (int k = 0; k < kGainCh; ++k) {
                if (k) s += ' ';
                s += v;
            }
        }
    m.tap_add.clear();
    for (int k = 0; k < kGainCh; ++k) m.tap_add += k ? " 0" : "0";

    /* Layers up to the last tap only. */
    const int n_run = kTaps[kNTaps - 1];
    if (g.n_layer < n_run) {
        fprintf(stderr, "radiance: krea2: the text encoder has %lld layers; its last tap is after "
                        "layer %d\n", (long long)g.n_layer, n_run);
        return RAD_E_INVAL;
    }
    m.te.resize((size_t)n_run);
    for (int l = 0; l < n_run; ++l) {
        TeLayer& L = m.te[(size_t)l];
        for (int t = 0; t < kNTaps; ++t) if (kTaps[t] == l + 1) L.tap = t;
        const char* lp = nm.f("%s.layers.%d", pre, l);
        L.w_n1 = wcopy(b, nm.f("te.blk.%d.attn_norm.weight", l),
                       nm.ckpt("%s.input_layernorm.weight", lp), RAD_F32, { g.n_embd },
                       RAD_ACCESS_PER_TOKEN, l);
        L.w_n2 = wcopy(b, nm.f("te.blk.%d.ffn_norm.weight", l),
                       nm.ckpt("%s.post_attention_layernorm.weight", lp), RAD_F32, { g.n_embd },
                       RAD_ACCESS_PER_TOKEN, l);
        L.w_qn = wcopy(b, nm.f("te.blk.%d.q_norm.weight", l), nm.ckpt("%s.self_attn.q_norm.weight", lp),
                       RAD_BF16, { g.head_dim }, RAD_ACCESS_PER_TOKEN, l);
        L.w_kn = wcopy(b, nm.f("te.blk.%d.k_norm.weight", l), nm.ckpt("%s.self_attn.k_norm.weight", lp),
                       RAD_BF16, { g.head_dim }, RAD_ACCESS_PER_TOKEN, l);
        if (!L.w_n1 || !L.w_n2 || !L.w_qn || !L.w_kn) return RAD_E_INVAL;
        L.op_n1 = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(L.w_n1)),
                     { m.b_tx }, { m.a_th.x });
        RAD_ARCH_TRY(L.q_h.declare(b, g, m.a_th, g.n_embd));
        RAD_ARCH_TRY(L.qkv.declare(b, nm, g, nm.f("te.blk.%d.attn_qkv", l), q_dim + 2 * kv_dim,
                                   g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                   { nm.ckpt("%s.self_attn.q_proj.weight", lp),
                                     nm.ckpt("%s.self_attn.k_proj.weight", lp),
                                     nm.ckpt("%s.self_attn.v_proj.weight", lp) },
                                   m.a_th, m.b_tkv, T, { q_dim, kv_dim, kv_dim }));
        L.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                           RAD_INT("n_head", g.n_head),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                           RAD_STR("mode", "imrope"),
                                           RAD_INT("rotary_dim", g.head_dim),
                                           RAD_STR("sections", nm.f("%s", sections))),
                                RAD_WEIGHTS(L.w_qn, L.w_kn)),
                      { m.b_tkv }, { m.b_tkv });
        L.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)g.head_dim)),
                                            RAD_INT("max_seqlen", T)),
                                 RAD_NOWEIGHTS),
                       { m.b_tkv }, { m.a_tattn.x });
        RAD_ARCH_TRY(L.q_attn.declare(b, g, m.a_tattn, q_dim));
        RAD_ARCH_TRY(L.o.declare(b, nm, g, nm.f("te.blk.%d.attn_output", l), g.n_embd, q_dim,
                                 RAD_SHARD_COL, grp_layer(l),
                                 { nm.ckpt("%s.self_attn.o_proj.weight", lp) }, m.a_tattn, m.b_th2,
                                 T));
        L.op_ar1 = all_reduce(b, g, m.b_th2, T);
        L.op_add1 = add_op(b, T, g.n_embd, m.b_tx, m.b_th2, m.b_tx);
        L.op_n2 = rw(b, RAD_OP(b, "rmsnorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", g.n_embd),
                                          RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(L.w_n2)),
                     { m.b_tx }, { m.a_th.x });
        RAD_ARCH_TRY(L.q_h2.declare(b, g, m.a_th, g.n_embd));
        RAD_ARCH_TRY(L.gate_up.declare(b, nm, g, nm.f("te.blk.%d.ffn_gate_up", l), 2 * g.n_ff,
                                       g.n_embd, RAD_SHARD_ROW, grp_layer(l),
                                       { nm.ckpt("%s.mlp.gate_proj.weight", lp),
                                         nm.ckpt("%s.mlp.up_proj.weight", lp) },
                                       m.a_th, m.b_tgu, T, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(L.gq.declare(b, g, m.b_tgu, m.a_tffn, g.n_ff, "silu", T, true));
        RAD_ARCH_TRY(L.down.declare(b, nm, g, nm.f("te.blk.%d.ffn_down", l), g.n_embd, g.n_ff,
                                    RAD_SHARD_COL, grp_layer(l),
                                    { nm.ckpt("%s.mlp.down_proj.weight", lp) }, m.a_tffn, m.b_th2,
                                    T));
        L.op_ar2 = all_reduce(b, g, m.b_th2, T);
        L.op_add2 = add_op(b, T, g.n_embd, m.b_tx, m.b_th2, m.b_tx);
        if (L.tap >= 0) {
            /* f32 arithmetic, rounded once into bf16 (`round` 0) */
            for (int p = 0; p < kNPresets; ++p) {
                L.op_gain[p] = rw(b, RAD_OP(b, "chan_affine",
                                            RAD_PARAMS(RAD_RANGE("M", 1, kTeRows),
                                                       RAD_INT("n", kGainCh),
                                                       RAD_STR("mul", m.tap_mul[p][L.tap].c_str()),
                                                       RAD_STR("add", m.tap_add.c_str()),
                                                       RAD_STR("mode", "fma"), RAD_STR("dtype", "bf16"),
                                                       RAD_INT("round", 0)),
                                            RAD_NOWEIGHTS),
                                  { m.b_tx }, { m.b_th2 });
                if (!L.op_gain[p]) return RAD_E_INVAL;
            }
            L.op_tap_g = rw(b, RAD_OP(b, "scatter_rows",
                                      RAD_PARAMS(RAD_RANGE("M", 1, kTeRows),
                                                 RAD_INT("n", g.n_embd), RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                            { m.b_th2, m.b_tidx, m.b_taps }, { m.b_taps });
        }
        if (L.tap >= 0)
            L.op_tap = rw(b, RAD_OP(b, "scatter_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, kTeRows), RAD_INT("n", g.n_embd),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          { m.b_tx, m.b_tidx, m.b_taps }, { m.b_taps });
        if (!L.op_n1 || !L.op_qkr || !L.op_attn || !L.op_add1 || !L.op_n2 || !L.op_add2 ||
            (L.tap >= 0 && (!L.op_tap || !L.op_tap_g)))
            return RAD_E_INVAL;
    }
    return m.op_embed && m.op_iota ? RAD_OK : RAD_E_INVAL;
}

/* One text-fusion block over at most `rows` rows of the residual `x`. */
static int declare_fuse_block(RadBuilder* b, Model& m, FuseBlock& F, const char* pre, int grp,
                              int64_t rows, rad_buf x, bool refiner) {
    F.x = x;
    Geom g = m.gf;
    // The installed Quark sources leave all refiner projections in BF16. Its
    // attention gate and SwiGLU must feed the BF16 views the linears read.
    if (m.comfy_source && refiner) g.w_bf16 = true;
    const BlockSource& src = block_source(m);
    Names& nm = m.nm;
    const int64_t D = g.n_embd, qd = g.q_dim(), hd = g.head_dim;
    const double eps = g.eps;
    const char* dn = nm.f("fuse.%d", grp - kGrpFuse);
    F.w_n1 = wcopy(b, nm.f("%s.norm1.weight", dn), nm.ckpt("%s.%s", pre, src.n1), RAD_F32, { D },
                   RAD_ACCESS_PER_REQUEST, grp);
    F.w_n2 = wcopy(b, nm.f("%s.norm2.weight", dn), nm.ckpt("%s.%s", pre, src.n2), RAD_F32, { D },
                   RAD_ACCESS_PER_REQUEST, grp);
    F.w_qn = wcopy(b, nm.f("%s.q_norm.weight", dn), nm.ckpt("%s.%s", pre, src.qn), RAD_F32,
                   { hd }, RAD_ACCESS_PER_REQUEST, grp);
    F.w_kn = wcopy(b, nm.f("%s.k_norm.weight", dn), nm.ckpt("%s.%s", pre, src.kn), RAD_F32,
                   { hd }, RAD_ACCESS_PER_REQUEST, grp);
    if (!F.w_n1 || !F.w_n2 || !F.w_qn || !F.w_kn) return RAD_E_INVAL;
    F.op_n1 = zc_norm(b, rows, D, eps, F.w_n1, F.x, m.a_fh.x);
    RAD_ARCH_TRY(F.q_h.declare(b, g, m.a_fh, D));
    RAD_ARCH_TRY(F.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), 3 * qd, D, RAD_SHARD_ROW,
                               grp_layer(grp),
                               { nm.ckpt("%s.%s", pre, src.q), nm.ckpt("%s.%s", pre, src.k),
                                 nm.ckpt("%s.%s", pre, src.v) },
                               m.a_fh, m.b_fqkv, rows, { qd, qd, qd }));
    RAD_ARCH_TRY(F.gate.declare(b, nm, g, nm.f("%s.attn_gate", dn), qd, D, RAD_SHARD_ROW,
                                grp_layer(grp), { nm.ckpt("%s.%s", pre, src.attn_gate) }, m.a_fh,
                                m.b_fg, rows));
    /* q/k norms alone (no rotary in the fusion), zero-centred. */
    F.op_qkn = rw(b, RAD_OP(b, "qk_norm_rope",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                       RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head),
                                       RAD_F64("theta", 10000.0), RAD_F64("eps", eps),
                                       RAD_INT("rotary_dim", 0), RAD_F64("wadd", 1.0)),
                            RAD_WEIGHTS(F.w_qn, F.w_kn)),
                  { m.b_fqkv }, { m.b_fqkv });
    F.op_attn = rw(b, RAD_OP(b, "attn_dense",
                             RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                        RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                        RAD_STR("dtype", "bf16"),
                                        RAD_F64("scale", 1.0 / std::sqrt((double)hd))),
                             RAD_NOWEIGHTS),
                   { m.b_fqkv }, { m.a_fattn.x });
    F.op_gq = out_gate(b, g, rows, qd, m.b_fg, m.a_fattn, &F.op_sig, &F.gq_tok);
    if (F.op_sig) RAD_ARCH_TRY(F.q_attn.declare(b, g, m.a_fattn, qd));
    RAD_ARCH_TRY(F.o.declare(b, nm, g, nm.f("%s.attn_output", dn), D, qd, RAD_SHARD_COL,
                             grp_layer(grp), { nm.ckpt("%s.%s", pre, src.out) },
                             m.a_fattn, m.b_fo, rows));
    F.op_ar1 = all_reduce(b, g, m.b_fo, rows);
    F.op_add1 = add_op(b, rows, D, F.x, m.b_fo, F.x);
    F.op_n2 = zc_norm(b, rows, D, eps, F.w_n2, F.x, m.a_fh.x);
    RAD_ARCH_TRY(F.q_h2.declare(b, g, m.a_fh, D));
    RAD_ARCH_TRY(F.gate_up.declare(b, nm, g, nm.f("%s.ffn_gate_up", dn), 2 * g.n_ff, D,
                                   RAD_SHARD_ROW, grp_layer(grp),
                                   { nm.ckpt("%s.%s", pre, src.gate), nm.ckpt("%s.%s", pre, src.up) },
                                   m.a_fh, m.b_fgu, rows, { g.n_ff, g.n_ff }));
    RAD_ARCH_TRY(F.gq.declare(b, g, m.b_fgu, m.a_fffn, g.n_ff, "silu", rows, true));
    RAD_ARCH_TRY(F.down.declare(b, nm, g, nm.f("%s.ffn_down", dn), D, g.n_ff, RAD_SHARD_COL,
                                grp_layer(grp), { nm.ckpt("%s.%s", pre, src.down) }, m.a_fffn,
                                m.b_fo, rows));
    F.op_ar2 = all_reduce(b, g, m.b_fo, rows);
    F.op_add2 = add_op(b, rows, D, F.x, m.b_fo, F.x);
    /* The calibration taps on the layer-wise blocks' linears (the refiners stay bf16), summed on
     * the host (CalibTap::host). */
    if (m.calib && !refiner && calib_layer_on(0)) {
        RAD_ARCH_TRY(F.tap_qkv.declare(b, nm, rows, nm.f("%s.attn_qkv", dn), m.a_fh.x, D, true));
        RAD_ARCH_TRY(F.tap_o.declare(b, nm, rows, nm.f("%s.attn_output", dn), m.a_fattn.x, qd, true));
        RAD_ARCH_TRY(F.tap_gu.declare(b, nm, rows, nm.f("%s.ffn_gate_up", dn), m.a_fh.x, D, true));
        RAD_ARCH_TRY(F.tap_dn.declare(b, nm, rows, nm.f("%s.ffn_down", dn), m.a_fffn.x, g.n_ff,
                                      true));
    }
    if (!F.op_n1 || !F.op_qkn || !F.op_attn || !F.op_gq || !F.op_add1 || !F.op_n2 || !F.op_add2)
        return RAD_E_INVAL;
    return RAD_OK;
}

static int declare_fusion(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gf;
    Names& nm = m.nm;
    const int64_t D = g.n_embd, qd = g.q_dim();
    const int64_t cond_rows = m.cond_rows;
    const int64_t RL = cond_rows * kNTaps;   /* the layer-wise blocks' rows */
    m.a_fh.x = decl_b(b, nm.f("fuse.h"), RAD_BF16, { RL, D });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_fh, "fuse.h", D, RL));
    m.b_fqkv = decl_b(b, nm.f("fuse.qkv"), RAD_BF16, { RL, 3 * qd });
    m.b_fg   = decl_b(b, nm.f("fuse.gate"), RAD_BF16, { RL, qd });
    m.a_fattn.x = decl_b(b, nm.f("fuse.attn"), RAD_BF16, { RL, qd });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_fattn, "fuse.attn", qd, RL));
    m.b_fo   = decl_b(b, nm.f("fuse.o"), RAD_BF16, { RL, D });
    m.b_fgu  = decl_b(b, nm.f("fuse.gate_up"), RAD_BF16, { RL, 2 * g.n_ff });
    m.a_fffn.x = decl_b(b, nm.f("fuse.ffn"), RAD_BF16, { RL, g.n_ff });
    m.b_fcu  = decl_b(b, nm.f("fuse.cu"), RAD_I32, { cond_rows + 1 });
    m.b_ft   = decl_b(b, nm.f("fuse.out"), RAD_BF16, { cond_rows, D });

    /* The layer-wise blocks attend within each token's twelve rows: cu 0, 12, 24, ... */
    m.op_fcu = rw(b, RAD_OP(b, "iota",
                            RAD_PARAMS(RAD_RANGE("M", 1, cond_rows + 1), RAD_INT("start", 0),
                                       RAD_INT("step", kNTaps)),
                            RAD_NOWEIGHTS),
                  {}, { m.b_fcu });
    const int nlw = (int)rad_meta_geti(meta, "transformer.num_layerwise_text_blocks", 2);
    const int nrf = (int)rad_meta_geti(meta, "transformer.num_refiner_text_blocks", 2);
    m.lw.resize((size_t)nlw);
    m.rf.resize((size_t)nrf);
    const char* fuse = m.source("transformer.text_fusion", "transformer.txtfusion");
    /* The feed-forward product's scale group is its reader's, the first layer-wise block's down
     * projection, which a recipe may keep at 128 where the other linears are at 256: the fusion's
     * 6912-wide product is 3456 a rank at two, which whole 128s tile and whole 256s do not. The
     * probe maps the weight through the block's own linear, which then does not map it again. */
    int64_t ffn_g8 = m.g8;
    if (m.i8 && nlw > 0) {
        const BlockSource& bs = block_source(m);
        LinearFP8& d0 = m.lw[0].down;
        RAD_ARCH_TRY(d0.probe(b, nm, g, nm.f("fuse.0.ffn_down"),
                              { nm.ckpt("%s.layerwise_blocks.0.%s", fuse, bs.down) }));
        if (d0.probed_i8) ffn_g8 = d0.probed_g8;
    }
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_fffn, "fuse.ffn", g.n_ff, RL, ffn_g8));
    for (int i = 0; i < nlw; ++i) {
        RAD_ARCH_TRY(declare_fuse_block(b, m, m.lw[(size_t)i],
                                        nm.ckpt("%s.layerwise_blocks.%d", fuse, i),
                                        kGrpFuse + i, RL, m.b_taps, false));
        /* Their attention reads the twelve-row bounds. */
        RAD_ARCH_TRY(rad_op_reads(b, m.lw[(size_t)i].op_attn, &m.b_fcu, 1));
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("fuse.mix.weight"),
                          nm.ckpt("%s.projector.weight", fuse)));
    /* The release stores the projector, embedders, modulations and output layer f32, which are
     * served bf16 as diffusers runs them: a recipe casts them. */
    if (!m.comfy_source && weight_codes_dtype(b, "fuse.mix.weight", RAD_BF16) != RAD_BF16) {
        fprintf(stderr, "radiance: krea2: 'fuse.mix.weight' is stored %s; convert with "
                        "data/recipes/krea-2-bf16.recipe or krea-2-fp8.recipe, which cast the "
                        "release's f32 tensors\n",
                rad_dtype_name(weight_codes_dtype(b, "fuse.mix.weight", RAD_BF16)));
        return RAD_E_UNSUPPORTED;
    }
    m.w_mix = decl_w(b, nm.f("fuse.mix.weight"), RAD_BF16, { 1, kNTaps }, RAD_ACCESS_PER_REQUEST,
                     RAD_SHARD_NONE, grp_layer(kGrpFuse));
    m.op_mix = rw(b, RAD_OP(b, "mix_rows",
                            RAD_PARAMS(RAD_RANGE("M", 1, cond_rows), RAD_INT("n", D),
                                       RAD_INT("k", kNTaps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_mix)),
                  { m.b_taps }, { m.b_ft });
    for (int i = 0; i < nrf; ++i)
        RAD_ARCH_TRY(declare_fuse_block(b, m, m.rf[(size_t)i],
                                        nm.ckpt("%s.refiner_blocks.%d", fuse, i),
                                        kGrpFuse + nlw + i, cond_rows, m.b_ft, true));
    if (!m.op_fcu || !m.w_mix || !m.op_mix) return RAD_E_INVAL;

    /* ---- txt_in, into each lane's conditioning store */
    const int64_t Dd = m.gd.n_embd;
    m.b_txa = decl_b(b, nm.f("txt.a"), RAD_BF16, { cond_rows, D });
    m.b_txb = decl_b(b, nm.f("txt.b"), RAD_BF16, { cond_rows, Dd });
    m.b_txt = decl_b(b, nm.f("txt.out"), RAD_BF16, { cond_rows, Dd });
    m.w_txn = wcopy(b, nm.f("txt.norm.weight"),
                    m.source("transformer.txt_in.norm.weight", "transformer.txtmlp.0.scale"), RAD_F32,
                    { D }, RAD_ACCESS_PER_REQUEST, kGrpTxtIn);
    m.op_txn = zc_norm(b, cond_rows, D, g.eps, m.w_txn, m.b_ft, m.b_txa);
    m.op_tx1 = dense_bias(b, nm, "txt.l1", m.source("transformer.txt_in.linear_1", "transformer.txtmlp.1"),
                          Dd, D, cond_rows, m.b_txa,
                          m.b_txb, &m.w_tx1, &m.b_tx1, RAD_ACCESS_PER_REQUEST, kGrpTxtIn);
    m.op_txg = unary(b, "gelu_tanh", cond_rows, Dd, m.b_txb, m.b_txb);
    m.op_tx2 = dense_bias(b, nm, "txt.l2", m.source("transformer.txt_in.linear_2", "transformer.txtmlp.3"),
                          Dd, Dd, cond_rows,
                          m.b_txb, m.b_txt, &m.w_tx2, &m.b_tx2, RAD_ACCESS_PER_REQUEST, kGrpTxtIn);
    /* Lane l's branch b at rows (2 l + b) cond_rows: the store's `stride` is two branches. */
    m.op_store = rw(b, RAD_OP(b, "lane_store",
                              RAD_PARAMS(RAD_RANGE("M", 1, cond_rows), RAD_INT("n", Dd),
                                         RAD_INT("stride", 2 * cond_rows),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { m.b_txt, m.b_store }, { m.b_store });
    return m.w_txn && m.op_txn && m.op_tx1 && m.op_txg && m.op_tx2 && m.op_store ? RAD_OK
                                                                                 : RAD_E_INVAL;
}

/* The DiT's six modulation rows, reordered to rms_mod's [shift | scale] pairs: the checkpoint
 * holds (prescale, preshift, pregate, postscale, postshift, postgate). */
static int map_mod_rows(RadBuilder* b, const char* declared, const char* src, int64_t D) {
    return map_rows(b, declared, { { src, (int)D, D }, { src, 0, D }, { src, (int)(2 * D), D },
                                   { src, (int)(4 * D), D }, { src, (int)(3 * D), D },
                                   { src, (int)(5 * D), D } });
}

static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs;
    const int64_t D = g.n_embd, hd = g.head_dim, qd = g.q_dim(), kvd = g.kv_dim();
    const int64_t C = m.C, L = g.n_layer;
    const double eps = g.eps;
    const int gx = kGrpDit;
    const int64_t NI = std::min<int64_t>(T, 2 * (int64_t)kMaxImageTokens);   /* image rows a pass */
    const BlockSource& src = block_source(m);

    /* ---- the timestep: [cos | sin] of 1000 bf16(t) over 256, linear, gelu_tanh, linear (temb);
     * the shared modulation from gelu_tanh(temb), then each block's table added (table_add), and
     * the final layer's from temb itself. */
    const int64_t te = rad_meta_geti(meta, "transformer.timestep_embed_dim", 256);
    m.b_tproj = decl_b(b, nm.f("dit.tproj"), RAD_BF16, { S, te });
    m.b_te1   = decl_b(b, nm.f("dit.te1"), RAD_BF16, { S, D });
    m.b_te1g  = decl_b(b, nm.f("dit.te1g"), RAD_BF16, { S, D });
    m.b_temb  = decl_b(b, nm.f("dit.temb"), RAD_BF16, { S, D });
    m.b_tembg = decl_b(b, nm.f("dit.tembg"), RAD_BF16, { S, D });
    m.b_tmod  = decl_b(b, nm.f("dit.tmod"), RAD_BF16, { S, 6 * D });
    m.b_mods  = decl_b(b, nm.f("dit.mods"), RAD_BF16, { S, L * 6 * D });
    m.b_fmod  = decl_b(b, nm.f("dit.fmod"), RAD_BF16, { S, 2 * D });
    auto temb = [&](int round) {
        return rw(b, RAD_OP(b, "timestep_embed",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", te),
                                       RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                       RAD_INT("round", round), RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  {}, { m.b_tproj });
    };
    if (m.generate || m.kroma_enhance) m.op_temb = temb(2);
    if (m.identity_edit) m.op_temb0 = temb(0);
    m.op_t1 = dense_bias(b, nm, "dit.t1", m.source("transformer.time_embed.linear_1", "transformer.tmlp.0"),
                         D, te, S, m.b_tproj,
                         m.b_te1, &m.w_t1, &m.b_t1, RAD_ACCESS_PER_TOKEN, gx);
    m.op_tg = unary(b, "gelu_tanh", S, D, m.b_te1, m.b_te1g);
    m.op_t2 = dense_bias(b, nm, "dit.t2", m.source("transformer.time_embed.linear_2", "transformer.tmlp.2"),
                         D, D, S, m.b_te1g,
                         m.b_temb, &m.w_t2, &m.b_t2, RAD_ACCESS_PER_TOKEN, gx);
    m.op_tg2 = unary(b, "gelu_tanh", S, D, m.b_temb, m.b_tembg);
    RAD_ARCH_TRY(map_mod_rows(b, nm.f("dit.mod.weight"),
                              m.source("transformer.time_mod_proj.weight", "transformer.tproj.1.weight"), D));
    m.w_mod = decl_w(b, nm.f("dit.mod.weight"), RAD_BF16, { 6 * D, D }, RAD_ACCESS_PER_TOKEN,
                     RAD_SHARD_NONE, grp_layer(gx));
    RAD_ARCH_TRY(map_mod_rows(b, nm.f("dit.mod.bias"),
                              m.source("transformer.time_mod_proj.bias", "transformer.tproj.1.bias"), D));
    m.b_mod = decl_w(b, nm.f("dit.mod.bias"), RAD_BF16, { 6 * D }, RAD_ACCESS_PER_TOKEN,
                     RAD_SHARD_NONE, grp_layer(gx));
    if (!m.w_mod || !m.b_mod) return RAD_E_INVAL;
    m.op_mod = rw(b, RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("N", 6 * D), RAD_INT("K", D),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_mod, m.b_mod)),
                  { m.b_tembg }, { m.b_tmod });
    /* Each block's table, its six rows reordered as the projection's, added to the shared
     * modulation into the block's 6D columns of `mods` (declared with the blocks). */
    /* The final layer's (scale, shift), reordered to (shift, scale). */
    {
        const char* table = m.source("transformer.final_layer.scale_shift_table", "transformer.last.modulation.lin");
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.final.table"), { { table, 1, 1 }, { table, 0, 1 } }));
        m.w_ftab = decl_w(b, nm.f("dit.final.table"), RAD_BF16, { 2, D }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_layer(gx));
    }
    m.op_ftab = rw(b, RAD_OP(b, "table_add",
                             RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", D), RAD_INT("L", 2),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.w_ftab)),
                   { m.b_temb }, { m.b_fmod });
    if ((!m.op_temb && !m.op_temb0) || !m.op_t1 || !m.op_tg || !m.op_t2 || !m.op_tg2 || !m.op_mod || !m.w_ftab ||
        !m.op_ftab)
        return RAD_E_INVAL;

    /* ---- the input rows: the image's latents a lane at a time through img_in, joined with the
     * lanes' text rows into the pass's [text | image] entries */
    m.b_lat  = decl_b(b, nm.f("dit.lat"), RAD_BF16, { NI, C });
    m.b_himg = decl_b(b, nm.f("dit.himg"), RAD_BF16, { m.identity_edit ? T : NI, D });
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
    m.op_imgin = dense_bias(b, nm, "dit.img_in", m.source("transformer.img_in", "transformer.first"),
                            D, C, NI, m.b_lat, m.b_himg,
                            &m.w_imgin, &m.b_imgin, RAD_ACCESS_PER_TOKEN, gx);
    if (m.identity_edit) {
        m.b_refin = decl_b(b, nm.f("dit.ref_input"), RAD_BF16, { NI, C }, RAD_BUF_PERSIST);
        m.op_refin = rw(b, RAD_OP(b, "gemm_nt_bias",
                                RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("N", D), RAD_INT("K", C),
                                           RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(m.w_imgin, m.b_imgin)),
                        { m.b_refin }, { m.b_himg });
        if (!m.b_refin || !m.op_refin) return RAD_E_INVAL;
    }
    m.op_join = rw(b, RAD_OP(b, "gather_rows2",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_store, m.b_himg }, { m.b_h });
    if (!m.op_randn || !m.op_lgather || !m.op_imgin || !m.op_join) return RAD_E_INVAL;

    /* ---- the blocks */
    m.a_hm.x = decl_b(b, nm.f("dit.hm"), RAD_BF16, { T, D });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_hm, "dit.hm", D));
    m.b_qkv = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { T, qd + 2 * kvd });
    m.b_g   = decl_b(b, nm.f("dit.gate"), RAD_BF16, { T, qd });
    m.a_attn.x = decl_b(b, nm.f("dit.attn"), RAD_BF16, { T, qd });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_attn, "dit.attn", qd));
    m.b_ao = decl_b(b, nm.f("dit.ao"), RAD_BF16, { T, D });
    m.b_gu = decl_b(b, nm.f("dit.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    m.a_ffn.x = decl_b(b, nm.f("dit.ffn"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(declare_act(b, m, g, m.a_ffn, "dit.ffn", g.n_ff));

    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims_rope");
    const int64_t a0 = ax.size() == 3 ? (int64_t)ax[0] : 32, a1 = ax.size() == 3 ? (int64_t)ax[1] : 48,
                  a2 = ax.size() == 3 ? (int64_t)ax[2] : 48;
    if (a0 + a1 + a2 != hd) {
        fprintf(stderr, "radiance: krea2: transformer.axes_dims_rope must sum to the head\n");
        return RAD_E_INVAL;
    }
    const char* sections = nm.f("%lld %lld %lld", (long long)a0 / 2, (long long)a1 / 2,
                                (long long)a2 / 2);
    const double theta = rad_meta_getf(meta, "transformer.rope_theta", 1000.0);

    /* The modulated norm, gated by the branch before it when `gated`, into the next linear's
     * input: codes for fp8, and for rotated int8 where a library serves the rotating twin
     * (rms_mod_had_quant_i8g, Model::norm_i8); the bf16 plane for bf16 and for rotated int8
     * without it, whose quantiser then runs after it (DitLayer::q_n1, q_n2). */
    m.norm_i8 = m.i8 && !g.w_bf16 && rad_op_declared(b, "rms_mod_had_quant_i8g");
    auto mod_norm = [&](rad_weight w, bool gated) {
        const bool q = (!g.w_bf16 && !m.i8) || m.norm_i8;
        rad_op op = q ? RAD_OP(b, m.norm_i8 ? "rms_mod_had_quant_i8g" : "rms_mod_quant_fp8",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_F64("eps", eps),
                                          RAD_INT("group", m.norm_i8 ? m.a_hm.g8
                                                                     : (int64_t)RAD_FP8_BLOCK),
                                          RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16"),
                                          RAD_F64("wadd", 1.0), RAD_INT("norm_once", 1)),
                               RAD_WEIGHTS(w))
                      : RAD_OP(b, "rms_mod",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D), RAD_F64("eps", eps),
                                          RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16"),
                                          RAD_F64("wadd", 1.0), RAD_INT("norm_once", 1)),
                               RAD_WEIGHTS(w));
        if (!op) return op;
        rad_buf rd[3] = { m.b_mods, m.b_h, m.b_ao };
        rad_buf wq[3] = { m.a_hm.cq(), m.a_hm.cs(), m.b_h };
        rad_buf wb[2] = { m.a_hm.x, m.b_h };
        rad_op_reads(b, op, rd, gated ? 3 : 2);
        if (q) rad_op_writes(b, op, wq, 3);
        else   rad_op_writes(b, op, wb, 2);
        return op;
    };

    m.dit.resize((size_t)L);
    for (int64_t l = 0; l < L; ++l) {
        DitLayer& B = m.dit[(size_t)l];
        const int li = (int)l;
        const int grp = kGrpDit + 1 + li;
        const char* pre = nm.ckpt(m.source("transformer.transformer_blocks.%d", "transformer.blocks.%d"), li);
        const char* dn = nm.f("dit.blk.%d", li);
        B.w_n1 = wcopy(b, nm.f("%s.norm1.weight", dn), nm.ckpt("%s.%s", pre, src.n1), RAD_BF16,
                       { D }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_n2 = wcopy(b, nm.f("%s.norm2.weight", dn), nm.ckpt("%s.%s", pre, src.n2), RAD_BF16,
                       { D }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_qn = wcopy(b, nm.f("%s.q_norm.weight", dn), nm.ckpt("%s.%s", pre, src.qn),
                       RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
        B.w_kn = wcopy(b, nm.f("%s.k_norm.weight", dn), nm.ckpt("%s.%s", pre, src.kn),
                       RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
        if (!B.w_n1 || !B.w_n2 || !B.w_qn || !B.w_kn) return RAD_E_INVAL;
        {
            const char* table = nm.ckpt("%s.%s", pre, m.source("scale_shift_table", "mod.lin"));
            if (m.comfy_source) {
                // The raw checkpoint flattens these six rows into one vector.
                RAD_ARCH_TRY(map_mod_rows(b, nm.f("%s.table", dn), table, D));
            } else {
                RAD_ARCH_TRY(map_rows(b, nm.f("%s.table", dn),
                                      { { table, 1, 1 }, { table, 0, 1 }, { table, 2, 1 },
                                        { table, 4, 1 }, { table, 3, 1 }, { table, 5, 1 } }));
            }
            B.w_tab = decl_w(b, nm.f("%s.table", dn), RAD_BF16, { 6, D }, RAD_ACCESS_PER_TOKEN,
                             RAD_SHARD_NONE, grp_layer(grp));
            B.op_tab = rw(b, RAD_OP(b, "table_add",
                                    RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 6 * D),
                                               RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                                    RAD_WEIGHTS(B.w_tab)),
                          { m.b_tmod }, { m.b_mods });
            if (!B.w_tab || !B.op_tab) return RAD_E_INVAL;
        }
        B.op_n1 = mod_norm(B.w_n1, l > 0);
        if (m.i8 && !m.norm_i8) RAD_ARCH_TRY(B.q_n1.declare(b, g, m.a_hm, D));
        if (l == 0) B.qkv = m.qkv0;
        RAD_ARCH_TRY(B.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), qd + 2 * kvd, D,
                                   RAD_SHARD_ROW, grp_layer(grp),
                                   { nm.ckpt("%s.%s", pre, src.q), nm.ckpt("%s.%s", pre, src.k),
                                     nm.ckpt("%s.%s", pre, src.v) },
                                   m.a_hm, m.b_qkv, 0, { qd, kvd, kvd }));
        RAD_ARCH_TRY(B.gate.declare(b, nm, g, nm.f("%s.attn_gate", dn), qd, D, RAD_SHARD_ROW,
                                    grp_layer(grp), { nm.ckpt("%s.%s", pre, src.attn_gate) },
                                    m.a_hm, m.b_g));
        B.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                           RAD_INT("n_head", g.n_head),
                                           RAD_INT("n_head_kv", g.n_head_kv),
                                           RAD_F64("theta", theta), RAD_F64("eps", eps),
                                           RAD_STR("mode", "gptj_blocks"),
                                           RAD_INT("rotary_dim", hd), RAD_STR("sections", sections),
                                           RAD_F64("wadd", 1.0)),
                                RAD_WEIGHTS(B.w_qn, B.w_kn)),
                      { m.b_qkv }, { m.b_qkv });
        // Match the reference's BF16 additive attention bias. v1.2 uses boost 4;
        // Identity Edit V2 recommends boost 2 for restaging (configured at declaration).
        const double boost = rad_meta_getf(meta, "pipeline.identity_ref_boost", 2.0);
        if (!std::isfinite(boost) || boost <= 0 || boost > 16) return RAD_E_INVAL;
        const float identity_bias = rad_bf16_to_f32(rad_f32_to_bf16(std::log(float(boost))));
        if (m.identity_edit)
            B.op_attn_ref = rw(b, RAD_OP(b, "attn_dense_ref_bias",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                            RAD_INT("gqa", g.gqa()), RAD_INT("causal", 0),
                                            RAD_STR("dtype", "bf16"), RAD_F64("ref_bias", identity_bias),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)hd))),
                                 RAD_NOWEIGHTS),
                       { m.b_qkv }, { m.a_attn.x });
        if (m.generate || m.kroma_enhance)
            B.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", hd),
                                            RAD_INT("gqa", g.gqa()), RAD_INT("causal", 0),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)hd))),
                                 RAD_NOWEIGHTS),
                       { m.b_qkv }, { m.a_attn.x });
        B.op_gq = out_gate(b, g, T, qd, m.b_g, m.a_attn, &B.op_sig, &B.gq_tok);
        if (B.op_sig) RAD_ARCH_TRY(B.q_attn.declare(b, g, m.a_attn, qd));
        RAD_ARCH_TRY(B.o.declare(b, nm, g, nm.f("%s.attn_output", dn), D, qd, RAD_SHARD_COL,
                                 grp_layer(grp), { nm.ckpt("%s.%s", pre, src.out) },
                                 m.a_attn, m.b_ao));
        B.op_ar1 = all_reduce(b, g, m.b_ao, T);
        B.op_n2 = mod_norm(B.w_n2, true);
        if (m.i8 && !m.norm_i8) RAD_ARCH_TRY(B.q_n2.declare(b, g, m.a_hm, D));
        RAD_ARCH_TRY(B.gate_up.declare(b, nm, g, nm.f("%s.ffn_gate_up", dn), 2 * g.n_ff, D,
                                       RAD_SHARD_ROW, grp_layer(grp),
                                       { nm.ckpt("%s.%s", pre, src.gate), nm.ckpt("%s.%s", pre, src.up) },
                                       m.a_hm, m.b_gu, 0, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(B.gq.declare(b, g, m.b_gu, m.a_ffn, g.n_ff, "silu", 0, true));
        RAD_ARCH_TRY(B.down.declare(b, nm, g, nm.f("%s.ffn_down", dn), D, g.n_ff, RAD_SHARD_COL,
                                    grp_layer(grp), { nm.ckpt("%s.%s", pre, src.down) }, m.a_ffn,
                                    m.b_ao));
        B.op_ar2 = all_reduce(b, g, m.b_ao, T);
        /* The calibration taps, summed on the host: the 28 blocks' Grams are 43 GB. */
        if (m.calib && calib_layer_on(li)) {
            RAD_ARCH_TRY(B.tap_qkv.declare(b, nm, T, nm.f("%s.attn_qkv", dn), m.a_hm.x, D, true));
            RAD_ARCH_TRY(B.tap_o.declare(b, nm, T, nm.f("%s.attn_output", dn), m.a_attn.x, qd, true));
            RAD_ARCH_TRY(B.tap_gu.declare(b, nm, T, nm.f("%s.ffn_gate_up", dn), m.a_hm.x, D, true));
            RAD_ARCH_TRY(B.tap_dn.declare(b, nm, T, nm.f("%s.ffn_down", dn), m.a_ffn.x, g.n_ff,
                                          true));
        }
        if (!B.op_n1 || !B.op_qkr || (!B.op_attn && !B.op_attn_ref) || !B.op_gq || !B.op_n2)
            return RAD_E_INVAL;
        if ((m.identity_edit && !B.op_attn_ref) || ((m.generate || m.kroma_enhance) && !B.op_attn))
            return RAD_E_INVAL;
    }

    /* ---- the output: the last block's feed-forward gated in, the image's rows picked out, the
     * final adaptive norm and proj_out, and the sampler's step */
    m.b_hi = decl_b(b, nm.f("dit.h_img"), RAD_BF16, { NI, D });
    m.b_fz = decl_b(b, nm.f("dit.fz"), RAD_BF16, { NI, D });
    m.b_v  = decl_b(b, nm.f("dit.v"), RAD_BF16, { NI, C });
    m.op_g2 = rw(b, RAD_OP(b, "gate_add",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                      RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                           RAD_NOWEIGHTS),
                 { m.b_ao, m.b_mods, m.b_h }, { m.b_h });
    m.op_gimg = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_h }, { m.b_hi });
    m.w_fn = wcopy(b, nm.f("dit.final.norm.weight"),
                   m.source("transformer.final_layer.norm.weight", "transformer.last.norm.scale"),
                   RAD_BF16, { D }, RAD_ACCESS_PER_TOKEN, gx);
    m.op_fn = rw(b, RAD_OP(b, "rms_mod",
                           RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D), RAD_F64("eps", eps),
                                      RAD_INT("gated", 0), RAD_STR("dtype", "bf16"),
                                      RAD_F64("wadd", 1.0), RAD_INT("norm_once", 1)),
                           RAD_WEIGHTS(m.w_fn)),
                 { m.b_fmod, m.b_hi }, { m.b_hi, m.b_fz });
    m.op_pout = dense_bias(b, nm, "dit.proj_out",
                           m.source("transformer.final_layer.linear", "transformer.last.linear"), C, D, NI,
                           m.b_fz, m.b_v, &m.w_pout, &m.b_pout, RAD_ACCESS_PER_TOKEN, gx);
    auto step_op = [&](rad_op op) { return rw(b, op, { m.b_v, m.b_state, m.b_prev }, { m.b_state, m.b_prev }); };
    if (m.kroma_enhance)
        m.op_euler_circ = step_op(RAD_OP(b, "flow_euler_patch",
                 RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                            RAD_INT("stride", (int64_t)kMaxImageTokens), RAD_INT("circular", 1),
                            RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS));
    if (m.identity_edit)
        m.op_euler_patch = step_op(RAD_OP(b, "flow_euler_patch",
                 RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                            RAD_INT("stride", (int64_t)kMaxImageTokens), RAD_STR("dtype", "bf16")),
                 RAD_NOWEIGHTS));
    if (m.generate)
        m.op_euler = step_op(RAD_OP(b, "flow_euler",
                 RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", C),
                            RAD_INT("stride", (int64_t)kMaxImageTokens), RAD_STR("dtype", "bf16")),
                 RAD_NOWEIGHTS));
    const bool steps = (!m.generate || m.op_euler) && (!m.identity_edit || m.op_euler_patch) &&
                       (!m.kroma_enhance || m.op_euler_circ);
    return m.op_g2 && m.op_gimg && m.w_fn && m.op_fn && m.op_pout && steps ? RAD_OK : RAD_E_INVAL;
}

/* The decoder: the latent denormalised, the 2 x 2 tokens unpacked to the VAE's 16 channels, then
 * Wan 2.1's decoder on one frame. Its resblock, conv_in, conv_out and post_quant_conv convolutions
 * are causal 3-D ones read at their last tap; the attention's and the upsamplers' are 2-D. */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    if (m.kroma_enhance && !m.generate && !m.identity_edit) {
        // The driver reads back the selected normalized state/preview lane.
        m.b_img = decl_b(b, m.nm.f("image_out"), RAD_U8,
                         {(int64_t)kMaxImageTokens * 256 * 3}, RAD_BUF_PERSIST);
        return m.b_img ? RAD_OK : RAD_E_INVAL;
    }
    Vae& v = m.dec;
    Names& nm = m.nm;
    v.nm = &nm;
    v.b = b;
    v.scope = "vdec";
    v.down = false;
    v.first_group = kGrpVaeDec;
    /* The decoder's images are sized for the largest picture a pass of this declare's rows can
     * hold: a sizing declare for a smaller arena level (RadBuildCtx::shape_probe) has fewer rows,
     * so the level a small picture commits carries a small decoder, not the 2048 x 2048 one. */
    const int64_t DT = std::min<int64_t>(kMaxImageTokens, m.gd.max_tok);
    v.base_px = DT * 4;
    v.form = VAE_CONV_CAUSAL;
    const int64_t base = rad_meta_geti(meta, "vae.base_dim", 96);
    const int64_t zd = rad_meta_geti(meta, "vae.z_dim", 16);
    const int64_t nres = rad_meta_geti(meta, "vae.num_res_blocks", 2);
    std::vector<double> mult = meta_list(meta, "vae.dim_mult");
    std::vector<double> td = meta_list(meta, "vae.temperal_downsample");
    if (mult.empty()) mult = { 1, 2, 4, 4 };
    if (td.empty()) td = { 0, 1, 1 };
    const std::vector<double> mean = meta_list(meta, "vae.latents_mean");
    const std::vector<double> sd = meta_list(meta, "vae.latents_std");
    if ((int64_t)mean.size() != zd || (int64_t)sd.size() != zd || mult.size() != 4) {
        fprintf(stderr, "radiance: krea2: the VAE's latents_mean / latents_std / dim_mult are not "
                        "Wan 2.1's\n");
        return RAD_E_INVAL;
    }
    /* The packed channel c 4 + k reads latent channel c: the statistics repeated four times. The
     * reference divides by bf16(1 / std) and adds the mean, each rounded. */
    for (int64_t k = 0; k < 4 * zd; ++k) {
        char t[64];
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", 1.0 / sd[(size_t)(k / 4)]);
        m.inv_std += t;
        std::snprintf(t, sizeof t, "%s%.9g", k ? " " : "", mean[(size_t)(k / 4)]);
        m.mean += t;
        m.ones += k ? " 1" : "1";
        m.zeros += k ? " 0" : "0";
    }
    const int64_t NT = kMaxImageTokens;
    m.b_dl  = decl_b(b, nm.f("vdec.lat"), RAD_BF16, { NT, 4 * zd });
    m.b_dl2 = decl_b(b, nm.f("vdec.lat2"), RAD_BF16, { NT, 4 * zd },
                     m.external_aux ? RAD_BUF_PERSIST : 0);
    m.b_decin = decl_b(b, nm.f("vdec.in"), RAD_BF16, { 4 * DT, zd });
    m.b_cu4 = decl_b(b, nm.f("vdec.cu"), RAD_I32, { 2 });
    m.op_dinv = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", m.inv_std.c_str()),
                                        RAD_STR("add", m.zeros.c_str()), RAD_STR("mode", "inv"),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_state, m.b_prev }, { m.b_dl });
    m.op_dadd = rw(b, RAD_OP(b, "chan_affine",
                             RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zd),
                                        RAD_STR("mul", m.ones.c_str()),
                                        RAD_STR("add", m.mean.c_str()), RAD_STR("mode", "fma"),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_dl }, { m.b_dl2 });
    if (m.external_aux && !m.local_vae) {
        const int64_t px = (int64_t)kMaxImageTokens * 256;
        m.b_img = decl_b(b, nm.f("image_out"), RAD_U8, { px * 3 }, RAD_BUF_PERSIST);
        return m.op_dinv && m.op_dadd && m.b_img ? RAD_OK : RAD_E_INVAL;
    }
    const int up = m.dec_up;
    m.op_dzero = rw(b, RAD_OP(b, "fill",
                              RAD_PARAMS(RAD_RANGE("M", 1, 4 * DT), RAD_INT("n", zd),
                                         RAD_STR("dtype", "bf16"), RAD_F64("value", 0.0)),
                              RAD_NOWEIGHTS),
                    {}, { m.b_decin });
    m.op_unpack = rw(b, RAD_OP(b, "d2s_add",
                               RAD_PARAMS(RAD_RANGE("M", 1, 4 * DT), RAD_INT("cin", 4 * zd),
                                          RAD_INT("cout", zd), RAD_INT("ft", 1),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_dl2, m.b_decin }, { m.b_decin });
    m.op_cu4 = rw(b, RAD_OP(b, "cu_repeat",
                            RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", 4)),
                            RAD_NOWEIGHTS),
                  {}, { m.b_cu4 });
    if (!m.op_dinv || !m.op_dadd || !m.op_dzero || !m.op_unpack || !m.op_cu4) return RAD_E_INVAL;

    /* dims = base * [mult[-1]] + mult reversed; up block i reads dims[i] (halved after an
     * upsampler) and writes dims[i + 1]. */
    std::vector<int64_t> dims{ base * (int64_t)mult.back() };
    for (int i = 3; i >= 0; --i) dims.push_back(base * (int64_t)mult[(size_t)i]);
    VImg x{ m.b_decin, zd, 0 };
    x = v.conv(x, zd, 1, 1, 1, "same", "vae.post_quant_conv");
    x = v.conv(x, dims[0], 3, 1, 1, "same", "vae.decoder.conv_in");
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.0");
    v.form = VAE_CONV_2D;
    x = v.attention(x, "vae.decoder.mid_block.attentions.0");
    v.form = VAE_CONV_CAUSAL;
    x = v.resblock(x, dims[0], "vae.decoder.mid_block.resnets.1");
    v.band_from = (int)v.ops.size();
    v.whole.push_back(m.b_decin);
    for (const VOp& o : v.ops) v.whole.push_back(o.y.buf);
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < nres + 1; ++r)
            x = v.resblock(x, dims[(size_t)i + 1], nm.f("vae.decoder.up_blocks.%d.resnets.%d", i, r));
        if (i != 3) {
            v.form = VAE_CONV_2D;
            x = v.conv(x, dims[(size_t)i + 1] / 2, 3, 1, 2, "same",
                       nm.f("vae.decoder.up_blocks.%d.upsamplers.0.resample.1", i));
            v.form = VAE_CONV_CAUSAL;
        }
    }
    x = v.norm(x, true, "vae.decoder.norm_out", 4);
    m.dec_out = v.conv(x, 3 * up * up, 3, 1, 1, "same", "vae.decoder.conv_out");
    if (!m.dec_out.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(m.b_cu4));
    const int64_t px = (int64_t)kMaxImageTokens * 256 * up * up;
    m.b_img = decl_b(b, nm.f("image_out"), RAD_U8, { px * 3 }, RAD_BUF_PERSIST);
    /* An upscaling head's 12 channels are RGB at twice the size, pixel-shuffled: channel
     * 4 o + 2 i + j of pixel (r, c) is colour o of pixel (2r + i, 2c + j). They leave as 12 bytes a
     * pixel and the driver deals them out on the host, which it walks anyway to hand the picture
     * on: nothing of the doubled size is held on the card. */
    if (up == 2 && m.gt.world > 1) {
        fprintf(stderr, "radiance: krea2: the upscaling decoder runs on one rank\n");
        return RAD_E_UNSUPPORTED;
    }
    m.op_rgb = rw(b, RAD_OP(b, "to_rgba8",
                            RAD_PARAMS(RAD_RANGE("M", 1, DT * 256), RAD_INT("n", 3 * up * up),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.dec_out.buf }, { m.b_img });
    if (!m.op_rgb) return RAD_E_INVAL;
    v.halo = v.band_halo();
    if (v.halo <= 0) {
        fprintf(stderr, "radiance: krea2: the decoder after its mid-block is not row-local\n");
        return RAD_E_INVAL;
    }
    /* More than one rank: each runs a band of the tail and the bands are gathered (qwenimage21's
     * scheme: a band is ceil(H / world) latent rows plus a halo each side). Level 0 is the
     * unpacked latent, two rows a token row, eight pixels a latent row. */
    const int world = m.gt.world;
    if (world > 1) {
        const int64_t px = (int64_t)kMaxImageTokens * 256;
        const int64_t H0 = 4 * (int64_t)kMaxImageTokens;
        const int64_t bpx = (H0 / world + H0 / (2 * v.halo) + 1) * 64;
        m.b_rgbf = decl_b(b, nm.f("vdec.bands"), RAD_BF16, { world * bpx, 3 });
        m.op_bands = rw(b, RAD_OP(b, "all_gather",
                                  RAD_PARAMS(RAD_INT("world_size", world),
                                             RAD_RANGE("numel", 1, bpx * 3),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { m.dec_out.buf }, { m.b_rgbf });
        m.op_rgb_bands = rw(b, RAD_OP(b, "to_rgba8",
                                      RAD_PARAMS(RAD_RANGE("M", 1, px), RAD_INT("n", 3),
                                                 RAD_STR("dtype", "bf16")),
                                      RAD_NOWEIGHTS),
                            { m.b_rgbf }, { m.b_img });
        if (!m.op_bands || !m.op_rgb_bands) return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS) return RAD_E_INVAL;
    /* A sizing declare (RadBuildCtx::shape_probe, the arena's smaller levels) runs beside the
     * real one's state and must not touch it: it declares into a model of its own, which nothing
     * issues from. */
    std::unique_ptr<Model> sizing = ctx->shape_probe ? std::make_unique<Model>() : nullptr;
    Model& m = sizing ? *sizing : g_model[ctx->rank];
    m = Model{};
    m.nm = Names(ctx->scope);
    m.external_aux = rad_meta_geti(meta, "pipeline.external_auxiliary", 0) != 0;
    m.local_vae = m.external_aux && rad_meta_geti(meta, "pipeline.local_vae", 0) != 0;
    m.dec_up = (int)rad_meta_geti(meta, "vae.decode_upscale", 1);
    if (m.dec_up != 1 && m.dec_up != 2) {
        fprintf(stderr, "radiance: krea2: vae.decode_upscale is 1 or 2\n");
        return RAD_E_INVAL;
    }
    m.comfy_source = rad_meta_geti(meta, "transformer.comfy_source", 0) != 0;
    RAD_ARCH_TRY(check_format(meta));
    RAD_ARCH_TRY(geom_from(m.gt, meta, ctx, "bf16", RAD_BF16));
    Names& nm = m.nm;
    /* Qwen3VLModel's tensors (language_model.*) or a ...ForConditionalGeneration's
     * (model.language_model.*). */
    m.te_pre = std::strstr(rad_meta_gets(meta, "architectures", ""), "ForConditionalGeneration")
                   ? "model.language_model" : "language_model";
    m.turbo = std::strstr(rad_meta_gets(meta, "pipeline._class_name", ""), "Turbo") != nullptr ||
              rad_meta_geti(meta, "pipeline.is_distilled", 0) != 0;
    m.modes = modes_of(meta, &m.multi);
    if (m.modes.empty()) {
        fprintf(stderr, "radiance: krea2: pipeline.modes '%s' names a mode twice or one that is "
                        "not generate, identity_edit or enhance\n", rad_meta_gets(meta, "pipeline.modes", ""));
        return RAD_E_INVAL;
    }
    for (int k : m.modes) {
        m.generate      |= k == kModeGenerate;
        m.identity_edit |= k == kModeEdit;
        m.kroma_enhance |= k == kModeEnhance;
    }
    if ((m.identity_edit || m.kroma_enhance) && (!m.external_aux || !m.turbo))
        return RAD_E_UNSUPPORTED;
    /* The conditioning store holds the largest mode's rows (RadGeneratorDecl::mode_name). */
    if (m.identity_edit) m.cond_rows = kEditCondRows;

    /* ---- the text fusion's and the DiT's geometry, off the transformer's config */
    Geom& gf = m.gf;
    gf = m.gt;
    gf.n_embd = rad_meta_geti(meta, "transformer.text_hidden_dim", 2560);
    gf.n_head_all = rad_meta_geti(meta, "transformer.text_num_attention_heads", 20);
    gf.n_head_kv_all = rad_meta_geti(meta, "transformer.text_num_key_value_heads", gf.n_head_all);
    gf.head_dim = gf.n_embd / gf.n_head_all;
    gf.n_ff_all = rad_meta_geti(meta, "transformer.text_intermediate_size", 6912);
    gf.eps = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-5);
    gf.max_tok = m.cond_rows * kNTaps;
    RAD_ARCH_TRY(divide_or_fail(gf.n_head_all, gf.world, "the text fusion's heads", &gf.n_head));
    RAD_ARCH_TRY(divide_or_fail(gf.n_head_kv_all, gf.world, "the text fusion's KV heads",
                                &gf.n_head_kv));
    RAD_ARCH_TRY(divide_or_fail(gf.n_ff_all, gf.world, "the text fusion's feed-forward width",
                                &gf.n_ff));
    if (gf.n_head != gf.n_head_kv || gf.head_dim != 128) {
        fprintf(stderr, "radiance: krea2: the text fusion must be multi-head at head_dim 128\n");
        return RAD_E_UNSUPPORTED;
    }
    Geom& gd = m.gd;
    gd = m.gt;
    gd.n_layer    = rad_meta_geti(meta, "transformer.num_layers", 28);
    gd.head_dim   = rad_meta_geti(meta, "transformer.attention_head_dim", 128);
    gd.n_head_all = rad_meta_geti(meta, "transformer.num_attention_heads", 48);
    gd.n_head_kv_all = rad_meta_geti(meta, "transformer.num_key_value_heads", 12);
    gd.n_embd     = gd.head_dim * gd.n_head_all;
    gd.n_ff_all   = rad_meta_geti(meta, "transformer.intermediate_size", 16384);
    gd.eps        = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-5);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_attention_heads",
                                &gd.n_head));
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_kv_all, gd.world, "transformer.num_key_value_heads",
                                &gd.n_head_kv));
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "the DiT's feed-forward width", &gd.n_ff));
    gd.kv_off = 0;
    if (gd.n_layer >= 1000 || gf.n_layer > kGrpTxtIn - kGrpFuse) return RAD_E_UNSUPPORTED;
    m.C = rad_meta_geti(meta, "transformer.in_channels", 64);

    /* ---- bf16 or block fp8: what the container holds for the first DiT projection decides it
     * for every linear of every network (rad_fp8.h, Geom::w_bf16). */
    {
        LinearFP8& probe = m.qkv0;
        const BlockSource& src = block_source(m);
        const char* pre = m.source("transformer.transformer_blocks.0", "transformer.blocks.0");
        RAD_ARCH_TRY(probe.probe(b, nm, gd, "dit.blk.0.attn_qkv",
                                 { nm.ckpt("%s.%s", pre, src.q), nm.ckpt("%s.%s", pre, src.k),
                                   nm.ckpt("%s.%s", pre, src.v) }));
        RadEncoding e{};
        const bool known = weight_enc(b, nm.f("dit.blk.0.attn_qkv.weight"), &e);
        const bool plain = known && rad_enc_is(&e, "plain");
        gd.w_bf16 = gf.w_bf16 = m.gt.w_bf16 = plain;
        /* Or rotated int8 (linear_is_w8h; the narrower rotated forms decode to it): at the
         * 128-group grid, or IQ8R's 256 (a u8 scale per [1 x 256] under a bf16 one a row). The
         * activations then carry the rotated int8 pairs their producers write, at the weights'
         * scale group. */
        m.i8 = known && !plain && (linear_is_w8h(e) || linear_is_wnh(e));
        m.g8 = m.i8 ? linear_w8h_group(e) : (int64_t)RAD_FP8_BLOCK;
        if (m.i8 && (!rad_op_declared(b, "had_quant_act_i8g") ||
                     !rad_op_declared(b, "gated_had_quant_i8g"))) {
            fprintf(stderr, "radiance: krea2: the linears are rotated int8 and no loaded kernel "
                            "library declares had_quant_act_i8g and gated_had_quant_i8g, which "
                            "write their activations\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* GPTQ's Hessians are taken from the bf16 model, whose linears read the bf16 planes the taps
     * sum, at one rank (a column-split linear's rank sees a slice of K). A sizing declare declares
     * them too: its plan is the real one's at fewer rows. */
    if (calib_dir()) {
        if (!gd.w_bf16 || gd.world != 1) {
            fprintf(stderr, "radiance: krea2: RADIANCE_CALIB_DIR records the Hessians of a bf16 "
                            "container's linears at one rank; this one is %s at %d\n",
                    gd.w_bf16 ? "bf16" : "quantised", gd.world);
            return RAD_E_UNSUPPORTED;
        }
        m.calib = true;
        m.tap_live = true;
        m.calib_rows = 0;
    }

    /* ---- the per-image state, the conditioning store, and in issue order the language model,
     * the text fusion, the DiT and the decoder */
    const int64_t lane_rows = (int64_t)kMaxLanes * kMaxImageTokens;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * (int64_t)kMaxLanes * m.cond_rows, gd.n_embd }, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(declare_lora_names(b, m));
    if (m.external_aux) {
        if (m.gt.n_embd != gf.n_embd) return RAD_E_UNSUPPORTED;
        const int64_t tap_rows = std::max<int64_t>(m.identity_edit ? kEditCondRows : 0, kTeRows);
        m.b_taps = decl_b(b, nm.f("te.taps"), RAD_BF16,
                          { tap_rows * kNTaps, gf.n_embd }, RAD_BUF_PERSIST);
        if (!m.b_taps) return RAD_E_INVAL;
    } else RAD_ARCH_TRY(declare_te(b, meta, m));
    RAD_ARCH_TRY(declare_fusion(b, meta, m));
    RAD_ARCH_TRY(declare_dit(b, meta, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    /* ---- what the core drives: one declaration a mode, in `pipeline.modes` order. A sizing
     * declare names them too: they are the builder's record, which the core's LoRA declare reads
     * (a generator's adapters), not plugin state. */
    static thread_local std::string tmpl, drop;
    tmpl = std::string("<|im_start|>system\n") + kSysPrompt +
           "<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
    drop = std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n<|im_start|>user\n";
    for (size_t mi = 0; mi < m.modes.size(); ++mi) {
        const int mode = m.modes[mi];
        const bool edit = mode == kModeEdit, enhance = mode == kModeEnhance;
        /* A mode's own key (pipeline.mode.NAME.KEY) wins; `pipeline.KEY` is the first mode's, as
         * it is the only mode's without `pipeline.modes`. */
        auto mode_i = [&](const char* key, long long dflt) {
            char k[96];
            std::snprintf(k, sizeof k, "pipeline.mode.%s.%s", kModeNames[mode], key);
            const long long own = rad_meta_geti(meta, k, LLONG_MIN);
            if (own != LLONG_MIN) return own;
            std::snprintf(k, sizeof k, "pipeline.%s", key);
            return mi == 0 ? rad_meta_geti(meta, k, dflt) : dflt;
        };
        RadGeneratorDecl d{};
        d.name = enhance ? "kroma-enhance" : edit ? "krea2-edit" : m.turbo ? "krea-2-turbo" : "krea-2";
        d.mode_name = m.multi ? kModeNames[mode] : nullptr;
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = tmpl.c_str();
        d.tmpl_edit = tmpl.c_str();
        d.drop_prefix = drop.c_str();
        d.latent_channels = m.C;
        d.latent_scale = 16;
        d.size_multiple = 16;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = kMaxImageTokens;
        /* An identity edit takes the picture to edit, or a scene and the person to place in it. */
        d.max_refs = edit ? 2 : enhance ? 1 : 0;
        d.ref_area = 1;
        /* The ABI declares whole DiT patch grids. The image API reports the
         * identity edit's requested, pre-pad dimensions. */
        d.default_width = mode_i("default_width", edit ? 848 : 1024);
        d.default_height = mode_i("default_height", edit ? 1264 : 1024);
        /* Raw: 28 steps on the resolution-shifted schedule, guidance 4.5 in the card's terms.
         * Turbo: 8 steps at a fixed mu of 1.15 (base and max shift equal), no guidance. */
        d.default_steps = mode_i("default_steps", enhance ? 12 : edit ? 8 : m.turbo ? 8 : 28);
        d.n_sigmas = 0;
        d.sigmas = nullptr;
        d.shift = rad_meta_getf(meta, "scheduler.shift", 1.0);
        d.dyn_shift = (int32_t)rad_meta_geti(meta, "scheduler.use_dynamic_shifting", 1);
        d.shift_exp = std::strcmp(rad_meta_gets(meta, "scheduler.time_shift_type", "exponential"),
                                  "exponential") == 0;
        d.base_shift = m.turbo ? 1.15 : rad_meta_getf(meta, "scheduler.base_shift", 0.5);
        d.max_shift = m.turbo ? 1.15 : rad_meta_getf(meta, "scheduler.max_shift", 1.15);
        d.base_seq = rad_meta_geti(meta, "scheduler.base_image_seq_len", 256);
        d.max_seq = rad_meta_geti(meta, "scheduler.max_image_seq_len", 6400);
        d.shift_terminal = rad_meta_getf(meta, "scheduler.shift_terminal", 0.0);
        if (edit) {
            /* ComfyUI Krea2 is ModelSamplingFlux: shift is the exponential
             * mu, and simple selects from its 10000-entry sigma table. */
            d.dyn_shift = 1;
            d.shift_exp = 1;
            d.base_shift = d.max_shift = 1.15;
            d.base_seq = 256;
            d.max_seq = 6400;
            d.shift_terminal = 0.0;
            d.sigma_grid = 10000;
        }
        d.cfg_original = edit || enhance ? 0 : 1;
        d.default_cfg = edit || enhance ? 1.0 : m.turbo ? 0.0 : 4.5;
        d.default_negative = "";
        d.max_lanes = kMaxLanes;
        d.image_out = m.b_img;
        /* The mode's own bound; the store is laid out at the largest (m.cond_rows). */
        d.cond_rows = edit ? kEditCondRows : kCondRows;
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 0;
        d.cond_opts = edit || enhance ? 0 : RAD_GEN_COND_REBALANCE | RAD_GEN_COND_REBALANCE_PRESET;
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
    }
    if (ctx->shape_probe) return RAD_OK;
    rad_note(b, "rank %d/%d: Krea 2%s -- text encoder %d of %lld layers, text fusion %zu + %zu "
                "blocks, DiT %lld blocks (%lld/%lld heads a rank, ff %lld), %s linears",
             m.gt.rank, m.gt.world, m.turbo ? " Turbo" : "", kTaps[kNTaps - 1],
             (long long)m.gt.n_layer, m.lw.size(), m.rf.size(), (long long)gd.n_layer,
             (long long)gd.n_head, (long long)gd.n_head_kv, (long long)gd.n_ff,
             gd.w_bf16 ? "bf16" : !m.i8 ? "block-fp8" : m.g8 == 256 ? "rotated int8 (IQ8R, 256-group)"
                                                                      : "rotated int8");
    return RAD_OK;
}

/* ================================================================== step */
/* The language model over the prompt (the system turn included, as the reference runs it), each
 * tapped layer's rows scattered to the taps at row 12 t + i. */
static void step_te(RadCtx* c, const RadBatch* batch, const Model& m) {
    const Geom& g = m.gt;
    const int64_t T = batch->n_tok;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const int32_t opts = batch->gen_b ? batch->gen_b->cond_opts : 0;
    const int preset = (opts & RAD_GEN_COND_REBALANCE_PRESET) >> RAD_GEN_COND_REBALANCE_PRESET_SHIFT;
    const bool rebalance = (opts & RAD_GEN_COND_REBALANCE) && preset < kNPresets;
    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok),
                brows(m.b_tx, T));
    RAD_ISSUE_N(c, m.op_iota, T, brows(m.b_tidx, T));
    const RadOperand pos = praw2(batch->rope_pos, RAD_I32, 3, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    for (const TeLayer& L : m.te) {
        RAD_ISSUE_N(c, L.op_n1, T, brows(m.b_tx, T), RAD_W(L.w_n1), brows(m.a_th.x, T));
        L.q_h.step(c, T);
        L.qkv.step(c, m.a_th, m.b_tkv, T);
        RAD_ISSUE_N(c, L.op_qkr, T, brows(m.b_tkv, T), pos, RAD_W(L.w_qn), RAD_W(L.w_kn));
        RAD_ISSUE_N(c, L.op_attn, T, bcol(m.b_tkv, 0, q_dim, T), bcol(m.b_tkv, q_dim, kv_dim, T),
                    bcol(m.b_tkv, q_dim + kv_dim, kv_dim, T), cu, brows(m.a_tattn.x, T));
        L.q_attn.step(c, T);
        L.o.step(c, m.a_tattn, m.b_th2, T);
        if (L.op_ar1) RAD_ISSUE_N(c, L.op_ar1, T * g.n_embd, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add1, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));
        RAD_ISSUE_N(c, L.op_n2, T, brows(m.b_tx, T), RAD_W(L.w_n2), brows(m.a_th.x, T));
        L.q_h2.step(c, T);
        L.gate_up.step(c, m.a_th, m.b_tgu, T);
        L.gq.step(c, m.b_tgu, T);
        L.down.step(c, m.a_tffn, m.b_th2, T);
        if (L.op_ar2) RAD_ISSUE_N(c, L.op_ar2, T * g.n_embd, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));
        if (L.tap >= 0 && rebalance)
            RAD_ISSUE_N(c, L.op_gain[preset], T, brows(m.b_tx, T), brows(m.b_th2, T));
        if (L.tap >= 0)
            RAD_ISSUE_N(c, rebalance ? L.op_tap_g : L.op_tap, T,
                        brows(rebalance ? m.b_th2 : m.b_tx, T), brows(m.b_tidx, T),
                        brow_slice(m.b_taps, L.tap, (int64_t)kTeRows * kNTaps - L.tap,
                                   g.n_embd));
    }
}

/* One text-fusion block over `R` rows of its residual from row `r0`, bounded by `cu`. */
static void step_fuse(RadCtx* c, const Model& m, const FuseBlock& F, int64_t r0, int64_t R,
                      const RadOperand& cu) {
    const Geom& g = m.gf;
    const int64_t D = g.n_embd, qd = g.q_dim(), hd = g.head_dim;
    const RadOperand x = brow_slice(F.x, r0, R, D);
    RAD_ISSUE_N(c, F.op_n1, R, x, RAD_W(F.w_n1), brows(m.a_fh.x, R));
    F.q_h.step(c, R);
    F.tap_qkv.step(c, m.a_fh.x, R, m.tap_live);
    F.qkv.step(c, m.a_fh, m.b_fqkv, R);
    F.gate.step(c, m.a_fh, m.b_fg, R);
    RAD_ISSUE_N(c, F.op_qkn, R, brows(m.b_fqkv, R), RAD_NONE, RAD_W(F.w_qn), RAD_W(F.w_kn));
    RAD_ISSUE_N(c, F.op_attn, R, bcol(m.b_fqkv, 0, qd, R), bcol(m.b_fqkv, qd, qd, R),
                bcol(m.b_fqkv, 2 * qd, qd, R), cu, brows(m.a_fattn.x, R));
    if (F.op_sig) {
        RAD_ISSUE_N(c, F.op_sig, R, brows(m.b_fg, R), brows(m.b_fg, R));
        RAD_ISSUE_N(c, F.op_gq, R, brows(m.a_fattn.x, R), brows(m.b_fg, R), brows(m.a_fattn.x, R));
        F.q_attn.step(c, R);
    } else if (F.gq_tok) {
        RAD_ISSUE_N(c, F.op_gq, R, brows(m.b_fg, R), brows(m.a_fattn.x, R),
                    brows(m.a_fattn.cq(), R), brows(m.a_fattn.cs(), R), brows(m.a_fattn.x, R));
    } else {
        const int64_t rh = R * (qd / hd), nb = hd / RAD_FP8_BLOCK;
        RAD_ISSUE_N(c, F.op_gq, rh, RAD_P_T2(rad_buf_ptr(c, m.b_fg), RAD_BF16, rh, hd),
                    RAD_P_T2(rad_buf_ptr(c, m.a_fattn.x), RAD_BF16, rh, hd),
                    RAD_P_T2(rad_buf_ptr(c, m.a_fattn.cq()), m.i8 ? RAD_I8 : RAD_F8E4M3, rh, hd),
                    RAD_P_T2(rad_buf_ptr(c, m.a_fattn.cs()), RAD_F32, rh, nb),
                    RAD_P_T2(rad_buf_ptr(c, m.a_fattn.x), RAD_BF16, rh, hd));
    }
    F.tap_o.step(c, m.a_fattn.x, R, m.tap_live);
    F.o.step(c, m.a_fattn, m.b_fo, R);
    if (F.op_ar1) RAD_ISSUE_N(c, F.op_ar1, R * D, brows(m.b_fo, R), RAD_NONE);
    RAD_ISSUE_N(c, F.op_add1, R, x, brows(m.b_fo, R), x);
    RAD_ISSUE_N(c, F.op_n2, R, x, RAD_W(F.w_n2), brows(m.a_fh.x, R));
    F.q_h2.step(c, R);
    F.tap_gu.step(c, m.a_fh.x, R, m.tap_live);
    F.gate_up.step(c, m.a_fh, m.b_fgu, R);
    F.gq.step(c, m.b_fgu, R);
    F.tap_dn.step(c, m.a_fffn.x, R, m.tap_live);
    F.down.step(c, m.a_fffn, m.b_fo, R);
    if (F.op_ar2) RAD_ISSUE_N(c, F.op_ar2, R * D, brows(m.b_fo, R), RAD_NONE);
    RAD_ISSUE_N(c, F.op_add2, R, x, brows(m.b_fo, R), x);
}

/* The conditioning: the language model's taps, the text fusion over the tokens after the system
 * turn (the layer-wise blocks over each token's twelve taps, the mix, the refiner over the
 * tokens), txt_in, and the rows into every lane's store at this branch. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t P = G->rows, drop = m.external_aux ? 0 : batch->n_tok - P;
    const int64_t D = m.gf.n_embd, Dd = m.gd.n_embd, RL = P * kNTaps;
    if (!m.external_aux) step_te(c, batch, m);
    RAD_ISSUE_N(c, m.op_fcu, P + 1, brows(m.b_fcu, P + 1));
    for (const FuseBlock& F : m.lw) step_fuse(c, m, F, drop * kNTaps, RL, brows(m.b_fcu, P + 1));
    RAD_ISSUE_N(c, m.op_mix, P, brow_slice(m.b_taps, drop * kNTaps, RL, D), RAD_W(m.w_mix),
                brows(m.b_ft, P));
    const RadOperand cu = praw(G->seg_cu, RAD_I32, 2);
    for (const FuseBlock& F : m.rf) step_fuse(c, m, F, 0, P, cu);
    RAD_ISSUE_N(c, m.op_txn, P, brows(m.b_ft, P), RAD_W(m.w_txn), brows(m.b_txa, P));
    RAD_ISSUE_N(c, m.op_tx1, P, brows(m.b_txa, P), RAD_W(m.w_tx1), RAD_W(m.b_tx1), RAD_NONE,
                brows(m.b_txb, P));
    RAD_ISSUE_N(c, m.op_txg, P, brows(m.b_txb, P), brows(m.b_txb, P));
    RAD_ISSUE_N(c, m.op_tx2, P, brows(m.b_txb, P), RAD_W(m.w_tx2), RAD_W(m.b_tx2), RAD_NONE,
                brows(m.b_txt, P));
    RAD_ISSUE_N(c, m.op_store, P, brows(m.b_txt, P), praw(G->lane, RAD_I32, G->n_lane),
                brow_slice(m.b_store, G->branch * m.cond_rows,
                           2 * (int64_t)kMaxLanes * m.cond_rows - G->branch * m.cond_rows, Dd));
}

/* The tap's rows, and its files once the DiT's reach RADIANCE_CALIB_TOKENS: one per linear,
 * gram.r0.<dit.blk.L | fuse.I>.<linear>.bin, which a recipe's `gptq calib=DIR` reads for the
 * weight of that name; the attention gate's is q|k|v's, written under its own name too. */
static void calib_pass(RadCtx* c, const Model& m, int64_t N) {
    if (!m.calib || !m.tap_live) return;
    m.calib_rows += N;
    if (m.calib_rows < calib_target()) return;
    bool ok = true;
    int n = 0;
    auto write = [&](const char* pre, int i, const CalibTap& qkv, const CalibTap& o,
                     const CalibTap& gu, const CalibTap& dn) {
        if (!qkv.op) return;
        const std::pair<const CalibTap*, const char*> taps[] = {
            { &qkv, "attn_qkv" }, { &qkv, "attn_gate" }, { &o, "attn_output" },
            { &gu, "ffn_gate_up" }, { &dn, "ffn_down" } };
        for (const auto& t : taps) {
            char stem[64];
            std::snprintf(stem, sizeof stem, "%s.%d.%s", pre, i, t.second);
            ok = t.first->write(c, stem) && ok;
        }
        ++n;
    };
    for (size_t i = 0; i < m.lw.size(); ++i) {
        const FuseBlock& F = m.lw[i];
        write("fuse", (int)i, F.tap_qkv, F.tap_o, F.tap_gu, F.tap_dn);
    }
    for (size_t l = 0; l < m.dit.size(); ++l) {
        const DitLayer& B = m.dit[l];
        write("dit.blk", (int)l, B.tap_qkv, B.tap_o, B.tap_gu, B.tap_dn);
    }
    m.tap_live = false;
    fprintf(stderr, "radiance: krea2: wrote the Hessians of %d block(s) after %lld DiT rows "
                    "(%lld text-fusion rows) to %s%s\n", n, m.calib_rows,
            m.lw.empty() ? 0LL : m.lw[0].tap_qkv.rows, calib_dir(), ok ? "" : ", with errors");
}

/* One denoising step: the entries' modulation, the joint rows, the blocks, and the image rows'
 * output through the sampler. */
static void initialize_latent(RadCtx* c, const RadBatch* batch, const Model& m) {
    const auto& g = *batch->gen_b;
    const int64_t s = batch->n_seq, lane_rows = int64_t(kMaxLanes) * kMaxImageTokens;
    RAD_ISSUE_N(c, m.op_randn, g.n_img, praw(g.flags, RAD_I32, s), praw(g.seed, RAD_U32, 2 * s),
                praw(g.lane, RAD_I32, s), praw(g.img_cu, RAD_I32, s + 1), brows(m.b_state, lane_rows));
}

static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m, int mode) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const bool edit = mode == kModeEdit, enhance = mode == kModeEnhance;
    const int64_t N = batch->n_tok, S = batch->n_seq, NI = G->n_img;
    const int64_t NR = edit && G->n_mode_h ? G->n_mode_h[1] : 0;
    if (edit && (NR < 1 || NR > N - NI || !G->mode_cu || !G->size_px)) {
        rad_step_fail(c, "krea2 identity edit: denoise pass is missing reference or target geometry");
        return;
    }
    const int64_t D = g.n_embd, qd = g.q_dim(), kvd = g.kv_dim(), hd = g.head_dim;
    const int64_t L = g.n_layer, W = L * 6 * D, nD = D / RAD_FP8_BLOCK;
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = (int64_t)kMaxLanes * kMaxImageTokens;

    /* ---- modulation: the timestep MLP, the shared projection, each block's table, the final */
    RAD_ISSUE_N(c, edit ? m.op_temb0 : m.op_temb, S, praw(G->sigma, RAD_F32, S), brows(m.b_tproj, S));
    RAD_ISSUE_N(c, m.op_t1, S, brows(m.b_tproj, S), RAD_W(m.w_t1), RAD_W(m.b_t1), RAD_NONE,
                brows(m.b_te1, S));
    RAD_ISSUE_N(c, m.op_tg, S, brows(m.b_te1, S), brows(m.b_te1g, S));
    RAD_ISSUE_N(c, m.op_t2, S, brows(m.b_te1g, S), RAD_W(m.w_t2), RAD_W(m.b_t2), RAD_NONE,
                brows(m.b_temb, S));
    RAD_ISSUE_N(c, m.op_tg2, S, brows(m.b_temb, S), brows(m.b_tembg, S));
    RAD_ISSUE_N(c, m.op_mod, S, brows(m.b_tembg, S), RAD_W(m.w_mod), RAD_W(m.b_mod), RAD_NONE,
                brows(m.b_tmod, S));
    RAD_ISSUE_N(c, m.op_ftab, S, brows(m.b_temb, S), RAD_W(m.w_ftab), brows(m.b_fmod, S));

    /* ---- the rows: the images' latents (noise on a first step), img_in, joined with the text */
    if (!edit && !enhance) initialize_latent(c, batch, m);
    RAD_ISSUE_N(c, m.op_lgather, NI, brows(m.b_state, LR), lanes, icu, brows(m.b_lat, NI));
    RAD_ISSUE_N(c, m.op_imgin, NI, brows(m.b_lat, NI), RAD_W(m.w_imgin), RAD_W(m.b_imgin), RAD_NONE,
              brows(m.b_himg, NI));
    if (NR)
        RAD_ISSUE_N(c, m.op_refin, NR, brows(m.b_refin, NR), RAD_W(m.w_imgin),
                    RAD_W(m.b_imgin), RAD_NONE, brow_slice(m.b_himg, NI, NR, D));
    RAD_ISSUE_N(c, m.op_join, N, brows(m.b_store, 2 * (int64_t)kMaxLanes * m.cond_rows),
                brows(m.b_himg, NI + NR), praw(G->src, RAD_I32, N), brows(m.b_h, N));

    /* ---- the blocks; block l's modulation is columns [6 l D, 6 (l + 1) D) of `mods`:
     * (preshift, prescale), pregate, (postshift, postscale), postgate */
    const RadOperand pos = praw2(G->rope_f, RAD_F32, 4, N);
    auto mod = [&](int64_t l, int k, int width) { return bcol_at(m.b_mods, 0, W, (6 * l + k) * D,
                                                                 width * D, S); };
    const bool q8 = (!g.w_bf16 && !m.i8) || m.norm_i8;
    for (int64_t l = 0; l < L; ++l) {
        const DitLayer& B = m.dit[(size_t)l];
        /* The block's modulation: the shared projection plus its own table, into its columns. */
        RAD_ISSUE_N(c, B.op_tab, S, brows(m.b_tmod, S), RAD_W(B.w_tab),
                    bcol_at(m.b_mods, 0, W, l * 6 * D, 6 * D, S));
        if (q8)
            RAD_ISSUE_N(c, B.op_n1, N, l > 0 ? brows(m.b_ao, N) : RAD_NONE,
                        l > 0 ? mod(l - 1, 5, 1) : RAD_NONE, mod(l, 0, 2), RAD_W(B.w_n1), cu,
                        brows(m.b_h, N), brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n1, N, l > 0 ? brows(m.b_ao, N) : RAD_NONE,
                        l > 0 ? mod(l - 1, 5, 1) : RAD_NONE, mod(l, 0, 2), RAD_W(B.w_n1), cu,
                        brows(m.b_h, N), brows(m.a_hm.x, N));
        B.q_n1.step(c, N);
        B.tap_qkv.step(c, m.a_hm.x, N, m.tap_live);
        B.qkv.step(c, m.a_hm, m.b_qkv, N);
        B.gate.step(c, m.a_hm, m.b_g, N);
        RAD_ISSUE_N(c, B.op_qkr, N, brows(m.b_qkv, N), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        if (edit)
            RAD_ISSUE_N(c, B.op_attn_ref, N, bcol(m.b_qkv, 0, qd, N), bcol(m.b_qkv, qd, kvd, N),
                        bcol(m.b_qkv, qd + kvd, kvd, N), cu, brows(m.a_attn.x, N),
                        praw(G->mode_cu, RAD_I32, 3 * S + 1));
        else
            RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkv, 0, qd, N), bcol(m.b_qkv, qd, kvd, N),
                        bcol(m.b_qkv, qd + kvd, kvd, N), cu, brows(m.a_attn.x, N));
        if (B.op_sig) {
            RAD_ISSUE_N(c, B.op_sig, N, brows(m.b_g, N), brows(m.b_g, N));
            RAD_ISSUE_N(c, B.op_gq, N, brows(m.a_attn.x, N), brows(m.b_g, N), brows(m.a_attn.x, N));
            B.q_attn.step(c, N);
        } else if (B.gq_tok) {
            RAD_ISSUE_N(c, B.op_gq, N, brows(m.b_g, N), brows(m.a_attn.x, N),
                        brows(m.a_attn.cq(), N), brows(m.a_attn.cs(), N), brows(m.a_attn.x, N));
        } else {
            const int64_t rh = N * (qd / hd), nb = hd / RAD_FP8_BLOCK;
            RAD_ISSUE_N(c, B.op_gq, rh, RAD_P_T2(rad_buf_ptr(c, m.b_g), RAD_BF16, rh, hd),
                        RAD_P_T2(rad_buf_ptr(c, m.a_attn.x), RAD_BF16, rh, hd),
                        RAD_P_T2(rad_buf_ptr(c, m.a_attn.cq()), m.i8 ? RAD_I8 : RAD_F8E4M3, rh, hd),
                        RAD_P_T2(rad_buf_ptr(c, m.a_attn.cs()), RAD_F32, rh, nb),
                        RAD_P_T2(rad_buf_ptr(c, m.a_attn.x), RAD_BF16, rh, hd));
        }
        B.tap_o.step(c, m.a_attn.x, N, m.tap_live);
        B.o.step(c, m.a_attn, m.b_ao, N);
        if (B.op_ar1) RAD_ISSUE_N(c, B.op_ar1, N * D, brows(m.b_ao, N), RAD_NONE);
        if (q8)
            RAD_ISSUE_N(c, B.op_n2, N, brows(m.b_ao, N), mod(l, 2, 1), mod(l, 3, 2), RAD_W(B.w_n2),
                        cu, brows(m.b_h, N), brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n2, N, brows(m.b_ao, N), mod(l, 2, 1), mod(l, 3, 2), RAD_W(B.w_n2),
                        cu, brows(m.b_h, N), brows(m.a_hm.x, N));
        B.q_n2.step(c, N);
        B.tap_gu.step(c, m.a_hm.x, N, m.tap_live);
        B.gate_up.step(c, m.a_hm, m.b_gu, N);
        B.gq.step(c, m.b_gu, N);
        B.tap_dn.step(c, m.a_ffn.x, N, m.tap_live);
        B.down.step(c, m.a_ffn, m.b_ao, N);
        if (B.op_ar2) RAD_ISSUE_N(c, B.op_ar2, N * D, brows(m.b_ao, N), RAD_NONE);
    }
    (void)nD;
    calib_pass(c, m, N);
    /* ---- the last block's feed-forward gated in, the image rows out, the final layer */
    RAD_ISSUE_N(c, m.op_g2, N, brows(m.b_ao, N), mod(L - 1, 5, 1), cu, brows(m.b_h, N));
    RAD_ISSUE_N(c, m.op_gimg, NI, brows(m.b_h, N), praw(G->img_rows, RAD_I32, NI),
                brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_fn, NI, RAD_NONE, RAD_NONE, brows(m.b_fmod, S), RAD_W(m.w_fn), icu,
                brows(m.b_hi, NI), brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), RAD_W(m.b_pout), RAD_NONE,
                brows(m.b_v, NI));
    if (edit || enhance)
        RAD_ISSUE_N(c, edit ? m.op_euler_patch : m.op_euler_circ, NI, brows(m.b_v, NI), praw(G->sigma, RAD_F32, S),
                praw(G->sigma_next, RAD_F32, S), praw(G->cfg, RAD_F32, S),
                praw(G->pair, RAD_I32, S), lanes, praw(G->flags, RAD_I32, S),
                praw(G->seed, RAD_U32, 2 * S), icu, RAD_NONE, RAD_NONE, brows(m.b_state, LR),
                brows(m.b_prev, LR), praw2(G->size_px, RAD_F32, S, 2));
    else
        RAD_ISSUE_N(c, m.op_euler, NI, brows(m.b_v, NI), praw(G->sigma, RAD_F32, S),
                praw(G->sigma_next, RAD_F32, S), praw(G->cfg, RAD_F32, S),
                praw(G->pair, RAD_I32, S), lanes, praw(G->flags, RAD_I32, S),
                praw(G->seed, RAD_U32, 2 * S), icu, RAD_NONE, RAD_NONE, brows(m.b_state, LR),
                brows(m.b_prev, LR), praw(G->sigma_prev, RAD_F32, S),
                praw(G->sampler, RAD_I32, S), praw(G->step, RAD_I32, S));
}

/* One image's latent to RGB: denormalised, unpacked to the VAE's grid, decoded (in row bands
 * with more than one rank). */
static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m, int mode) {
    if (mode == kModeEnhance) return;
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = (G->dec_height + 15) / 16, W = (G->dec_width + 15) / 16, n = H * W, C = m.C;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    RAD_ISSUE_N(c, m.op_dinv, n, brow_slice(src, (int64_t)G->dec_lane * kMaxImageTokens, n, C),
                brows(m.b_dl, n));
    RAD_ISSUE_N(c, m.op_dadd, n, brows(m.b_dl, n), brows(m.b_dl2, n));
    /* The driver reads the denormalised packed rows for the HTTP VAE, unless the picture is
     * decoded here (--image-decode local). */
    if (m.external_aux && !m.local_vae) return;
    const int64_t zd = C / 4, H0 = 2 * H, W0 = 2 * W;
    RAD_ISSUE_N(c, m.op_dzero, H0 * W0, brows(m.b_decin, H0 * W0));
    RAD_ISSUE_N(c, m.op_unpack, H0 * W0,
                RAD_P_T2(rad_buf_ptr(c, m.b_dl2), RAD_BF16, H, W * C),
                RAD_P_T2(rad_buf_ptr(c, m.b_decin), RAD_BF16, H0, W0 * zd));
    RAD_ISSUE_N(c, m.op_cu4, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), brows(m.b_cu4, 2));
    const RadOperand cu = brows(m.b_cu4, 2);
    /* The decoder makes whole tokens: an edit's canvas that is not on the 16-pixel grid comes out
     * padded, and the driver crops it. */
    const int64_t npx = (H * 16) * (W * 16);
    const int world = m.gt.world, rank = m.gt.rank;
    const int64_t band = (H0 + world - 1) / world, halo = m.dec.halo;
    if (!m.op_bands || band + 2 * halo >= H0) {
        m.dec.issue(c, H0, W0, cu, nullptr);
        const int64_t ch = 3 * m.dec_up * m.dec_up;
        RAD_ISSUE_N(c, m.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, m.dec_out.buf), RAD_BF16, npx, ch),
                    RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, ch));
        return;
    }
    m.dec.issue(c, H0, W0, cu, nullptr, 0, (size_t)m.dec.band_from);
    const int64_t a = rank * band;
    const int64_t lo = std::max<int64_t>(0, a - halo), hi = std::min<int64_t>(H0, a + band + halo);
    m.dec.issue(c, hi - lo, W0, cu, nullptr, (size_t)m.dec.band_from, (size_t)-1, lo);
    const int64_t bpx = band * 8 * W0 * 8;
    const char* out = (const char*)rad_buf_ptr(c, m.dec_out.buf) +
                      (a - lo) * 8 * W0 * 8 * 3 * (int64_t)sizeof(uint16_t);
    RAD_ISSUE_N(c, m.op_bands, bpx * 3, RAD_P_T2(out, RAD_BF16, bpx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_rgbf), RAD_BF16, world * bpx, 3));
    RAD_ISSUE_N(c, m.op_rgb_bands, npx, RAD_P_T2(rad_buf_ptr(c, m.b_rgbf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_rank(c)];
    if (!batch->gen || !batch->gen_b) {
        rad_step_fail(c, "krea2 is an image generator and runs generator passes only");
        return;
    }
    /* The pass's mode (RadGenBatch::mode): an index into the declarations, in m.modes' order. */
    if (batch->gen_b->mode < 0 || batch->gen_b->mode >= (int32_t)m.modes.size()) {
        rad_step_fail(c, "krea2: a pass names a mode this program did not declare");
        return;
    }
    const int mode = m.modes[(size_t)batch->gen_b->mode];
    switch (batch->gen) {
    case RAD_GEN_PASS_COND:    step_cond(c, batch, m); return;
    case RAD_GEN_PASS_DENOISE: step_denoise(c, batch, m, mode); return;
    case RAD_GEN_PASS_INITIALIZE:
        if (mode != kModeEdit && mode != kModeEnhance) initialize_latent(c, batch, m);
        else rad_step_fail(c, "krea2: this mode cannot initialize a seed-only latent");
        return;
    case RAD_GEN_PASS_DECODE:  step_decode(c, batch, m, mode); return;
    default: rad_step_fail(c, "krea2: a generator pass of a kind this plugin does not know");
    }
}

/* ================================================================== the probe */
/* The rows a pass carries: one image at the largest size with guidance, its text both ways. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    bool listed = false;
    const std::vector<int> modes = modes_of(meta, &listed);
    out->gen_rows = 0;
    for (int k : modes)
        out->gen_rows = std::max<int64_t>(out->gen_rows, k == kModeEdit
                            ? 2 * (2 * (int64_t)kMaxEditImageTokens + kEditCondRows)
                            : 2 * ((int64_t)kMaxImageTokens + kCondRows));
    if (modes.empty()) return RAD_E_INVAL;
    out->gen_patches = 0;
    /* Every buffer the declare sizes from the step is sized by its rows alone (the rest are the
     * largest image's), so a sizing declare at fewer rows gives the arena's per-request levels. */
    out->shape_probe_ok = 1;
    return RAD_OK;
}

}  /* namespace krea2 */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(krea2)
RAD_ARCH_PLUGIN(krea2, "krea2", "", "0.1.0",
                "Krea 2 / Krea 2 Turbo: Qwen3-VL-4B taps through a text-fusion transformer, a 12.9B "
                "single-stream diffusion transformer over the joint text and image, and Wan 2.1's "
                "VAE; bf16, block-fp8, MXFP4 or rotated int8 linears")
#endif
