// Serial GPU gate for conditional top-16 proposal states and target coupling.
#include "rad_abi.h"
#include "rad_device.h"
#include "rad_spechub.h"
#include "device/device.h"
#include <dlfcn.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(int rc) { if (rc < 0) throw std::runtime_error(rad_dev_last_error()); }
static RadParam pi(const char* key, int value) {
    RadParam p{}; p.key = key; p.kind = RAD_P_INT; p.ival = value; return p;
}
static RadTensor mat(void* ptr, uint32_t dtype, int rows, int cols, int ld) {
    RadTensor t{}; t.data = ptr; t.dtype = dtype; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = ld; t.stride[1] = 1; return t;
}
static uint16_t bf(float x) { uint32_t v; std::memcpy(&v, &x, 4); return v >> 16; }
static const RadKernelInfo* kernel(void* lib, const char* name) {
    auto count = (int (*)())dlsym(lib, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(lib, "rad_kernel_at");
    if (!count || !at) throw std::runtime_error("missing catalogue");
    for (int i = 0; i < count(); ++i) {
        const auto* k = at(i);
        if (k && !std::strcmp(k->name, name)) return k;
    }
    throw std::runtime_error(name);
}
static void run(const RadKernelInfo* select, const RadKernelInfo* verify,
                RadStream stream, int steps, float temperature) {
    constexpr int M = 2, K = 16, R = 256, V = 64, pitch = 32, out_pitch = 9;
    const int rows = M * steps, astride = steps + 1;
    std::vector<int32_t> cand(rows * pitch, -1), anchors(M * astride, 2), out(M * out_pitch, -99);
    std::vector<float> unary(rows * pitch, -INFINITY);
    std::vector<uint16_t> hp(rows * R, bf(1)), pred(V * R), succ(V * R);
    for (int id = 0; id < V; ++id) for (int r = 0; r < R; ++r) {
        pred[id * R + r] = bf((float)(id % 4 + 1) / 256);
        succ[id * R + r] = bf((float)(id % 4) / 4);
    }
    for (int row = 0; row < rows; ++row) for (int c = 0; c < K; ++c) {
        cand[row * pitch + c] = (row * 7 + c * 3) % V;
        unary[row * pitch + c] = (float)((c * 5 + row) % 11) / 8;
    }
    RadDflashCoupleDraw draws[M] = {{{17, 10, 3, 0, 1}, temperature, 0},
                                   {{71, 20, 5, 1, 0}, 0, 0}};
    std::vector<RadDflashCoupleState> states(steps * M);
    std::vector<void*> allocations;
    auto upload = [&](const void* src, size_t n) {
        void* d = rad_dev_alloc(n, RAD_MEM_DEVICE);
        if (!d) throw std::runtime_error("allocation");
        allocations.push_back(d); check(rad_memcpy_async(d, src, n, stream)); return d;
    };
    void* dc = upload(cand.data(), cand.size() * 4);
    void* du = upload(unary.data(), unary.size() * 4);
    void* dh = upload(hp.data(), hp.size() * 2);
    void* da = upload(anchors.data(), anchors.size() * 4);
    void* dp = upload(pred.data(), pred.size() * 2);
    void* ds = upload(succ.data(), succ.size() * 2);
    void* dt = upload(out.data(), out.size() * 4);
    void* dd = upload(draws, sizeof draws);
    void* dst = upload(states.data(), states.size() * sizeof(states[0]));
    RadTensor a = mat(da, RAD_I32, 1, M * astride, M * astride);
    a.rank = 1; a.shape[0] = M * astride; a.stride[0] = 1;
    RadTensor st{}; st.data = dst; st.dtype = RAD_U32; st.rank = 3;
    st.shape[0] = steps; st.shape[1] = M; st.shape[2] = RAD_DFLASH_COUPLE_STATE_WORDS;
    st.stride[0] = M * RAD_DFLASH_COUPLE_STATE_WORDS;
    st.stride[1] = RAD_DFLASH_COUPLE_STATE_WORDS; st.stride[2] = 1;
    RadTensor tensors[] = {mat(dc,RAD_I32,rows,K,pitch), mat(du,RAD_F32,rows,K,pitch),
        mat(dh,RAD_BF16,rows,R,R), a, mat(dp,RAD_BF16,V,R,R), mat(ds,RAD_BF16,V,R,R),
        mat(dt,RAD_I32,M,out_pitch,out_pitch), mat(dd,RAD_U32,M,RAD_DFLASH_COUPLE_DRAW_WORDS,
        RAD_DFLASH_COUPLE_DRAW_WORDS), st};
    RadParam dtype{}; dtype.key = "dtype"; dtype.kind = RAD_P_STR; dtype.sval = "bf16";
    RadParam params[] = {pi("M",M),pi("steps",steps),pi("top_k",K),pi("rank",R),
                         pi("n_vocab",V),pi("anchor_stride",astride),dtype};
    RadArgs args{}; args.t = tensors; args.n_t = 9; args.p = params; args.n_p = 7; args.world_size = 1;
    check(select->launch(&args, stream));
    check(rad_memcpy_async(out.data(), dt, out.size() * 4, stream));
    check(rad_memcpy_async(states.data(), dst, states.size() * sizeof(states[0]), stream));
    check(rad_stream_sync(stream));
    for (int seq = 0; seq < M; ++seq) {
        int prev = anchors[seq * astride];
        for (int pos = 0; pos < steps; ++pos) {
            const auto& state = states[pos * M + seq];
            const int row = seq * steps + pos;
            float scores[K]; float maximum = -INFINITY; int best = 0;
            for (int c = 0; c < K; ++c) {
                const int id = cand[row * pitch + c];
                scores[c] = unary[row * pitch + c] + (float)(prev % 4 + 1) * (id % 4) / 4;
                if (scores[c] > maximum) { maximum = scores[c]; best = c; }
            }
            int expected = cand[row * pitch + best];
            if (draws[seq].draw.mode) {
                float q[K], sum = 0;
                for (int c = 0; c < K; ++c) scores[c] = (scores[c] - maximum) / (float)temperature;
                maximum = scores[0]; for (float x : scores) if (x > maximum) maximum = x;
                for (int c = 0; c < K; ++c) sum += q[c] = std::exp2((scores[c] - maximum)*0x1.715476p+0f);
                float qsum = 0;
                for (int c = 0; c < K; ++c) { q[c] /= sum; qsum += q[c]; }
                float cut = (float)rad_spechub_uniform(draws[seq].draw.seed, draws[seq].draw.base,
                                                 RAD_MTP_COUPLE_KEY_DRAFT + pos + 1)*qsum;
                int picked = K - 1;
                bool found = false;
                for (int c = 0; c < K; ++c) {
                    double recorded = 0;
                    for (int j = 0; j < state.count; ++j)
                        if (state.ids[j] == cand[row * pitch + c]) recorded = state.q[j];
                    if (std::abs(q[c] - recorded) > 3e-6)
                        throw std::runtime_error("Q mismatch");
                    cut -= q[c];
                    if (cut < 0 && !found) { picked = c; found = true; }
                }
                expected = cand[row * pitch + picked];
                if (!rad_mtp_couple_state_valid(state, V)) throw std::runtime_error("invalid state");
            } else if (state.status != 0) throw std::runtime_error("greedy status");
            if (out[seq * out_pitch + pos] != expected || state.x != expected || state.round != pos + 1 ||
                std::memcmp(&state.draw, &draws[seq].draw, sizeof state.draw))
                throw std::runtime_error("conditional path or state identity mismatch");
            prev = expected;
        }
        for (int pos = steps; pos < out_pitch; ++pos)
            if (out[seq * out_pitch + pos] != -99) throw std::runtime_error("sentinel overwritten");
    }

    // Exercise the device verifier with the sampled state on an unrelated target law.
    RadDflashCoupleState bound = states[0]; bound.pos = 12;
    RadSampleParams sp{}; sp.seed = bound.draw.seed; sp.pos = bound.pos;
    int32_t ids[V]; float values[V];
    for (int i = 0; i < V; ++i) { ids[i] = i; values[i] = (float)(-.05 * i); }
    int32_t token = -99, expected = -1;
    if (!rad_mtp_couple_decide(bound, ids, values, V, V,
            rad_spechub_uniform(sp.seed,sp.pos,RAD_SAMPLE_KEY_ACCEPT),
            rad_spechub_uniform(sp.seed,sp.pos,RAD_SAMPLE_KEY_RESID), &expected))
        throw std::runtime_error("reference verify refused");
    void* vi = upload(ids,sizeof ids); void* vv = upload(values,sizeof values);
    void* vp = upload(&sp,sizeof sp); void* vs = upload(&bound,sizeof bound);
    void* vt = upload(&token,sizeof token);
    RadTensor operands[] = {mat(vi,RAD_I32,1,V,V),mat(vv,RAD_F32,1,V,V),
        mat(vp,RAD_U32,1,sizeof(sp)/4,sizeof(sp)/4),
        mat(vs,RAD_U32,1,RAD_DFLASH_COUPLE_STATE_WORDS,RAD_DFLASH_COUPLE_STATE_WORDS),
        mat(vt,RAD_I32,1,1,1)};
    RadParam vpms[] = {pi("M",1),pi("n_cand",V),pi("n_vocab",V)};
    RadArgs va{}; va.t=operands; va.n_t=5; va.p=vpms; va.n_p=3; va.world_size=1;
    check(verify->launch(&va,stream)); check(rad_memcpy_async(&token,vt,4,stream));
    check(rad_stream_sync(stream));
    if (token != expected) throw std::runtime_error("device/reference verifier mismatch");
    for (void* ptr : allocations) rad_dev_free(ptr,RAD_MEM_DEVICE);
    std::printf("PASS top16 steps=%d temperature=%g sampled+greedy pitch32 states+Q+verify\n",steps,temperature);
}
int main(int argc,char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: native_dflash_couple LIBR4D SPECHUB");
        void* r4d=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        if (!r4d) throw std::runtime_error(dlerror());
        void* spec=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
        if (!spec) throw std::runtime_error(dlerror());
        check(rad_dev_set(0));
        if (rad::device_is_host() || std::strcmp(rad::device_backend_name(),"aql"))
            throw std::runtime_error("native AQL required");
        RadStream stream{}; check(rad_stream_create(&stream,0));
        for (int steps : {3,7}) for (float temp : {1e-30f,.7f,1.0f,1.3f})
            run(kernel(r4d,"dflash_select_coupled_bf16"),
                kernel(spec,"spechub_dflash_couple_verify"),stream,steps,temp);
        rad_stream_destroy(stream);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
