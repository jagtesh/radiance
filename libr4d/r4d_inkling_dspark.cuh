// Included by r4d_inkling.hip. The checkpoint has four target features,
// seven predicting rows and a 256-wide recurrent state, at TP1.
#include "r4d_inkling_tree.cuh"
#include "rad_spechub.h"
namespace {
bool draft_width(int rows) { return rows == 8 || rows == 16; }
constexpr int rank_rnn = 256, score_groups = 256;

__global__ void draft_mix(Bank taps, const B* fuse, const B* gain, Rows dst, int width, int layer,
                          const int* positions, int count, int ring, const int* slots) {
    int row = blockIdx.x, lane = threadIdx.x;
    if ((slots && slots[row] < 0) || (positions && row + ring < count))
        return;
    __shared__ float scratch[threads], coeff[4], mixed[2304];
    if (lane < 4) {
        float peak = -INFINITY, total = 0;
        for (int j = 0; j < 4; ++j)
            peak = fmaxf(peak, bf16_to_f32(fuse[layer * 4 + j]));
        for (int j = 0; j < 4; ++j)
            total += expf(bf16_to_f32(fuse[layer * 4 + j]) - peak);
        coeff[lane] =
            bf16_to_f32(f32_to_bf16(expf(bf16_to_f32(fuse[layer * 4 + lane]) - peak) / total));
    }
    __syncthreads();
    float ss = 0;
    for (int i = lane; i < width; i += threads) {
        float v = 0;
        for (int t = 0; t < 4; ++t)
            v += coeff[t] * get(taps.state[t], row, i);
        mixed[i] = v;
        ss += v * v;
    }
    float scale = rsqrtf(reduce(ss, scratch) / width + 1e-6f);
    int target = positions ? (positions[row] & (ring - 1)) : row;
    for (int i = lane; i < width; i += threads)
        put(dst, target, i, mixed[i] * scale * bf16_to_f32(gain[i]));
}

__global__ void draft_embed(const int* ids, Rows table, const B* gain, const B* mask, Rows dst,
                            int width, int vocab) {
    int row = blockIdx.x, lane = threadIdx.x;
    if (row) {
        for (int j = lane; j < width; j += threads)
            dst.p[row * dst.ld + j] = mask[j];
        return;
    }
    int id = ids[0];
    float sum = 0;
    __shared__ float scratch[threads];
    const B* x = table.p + ((unsigned)id < (unsigned)vocab ? id : 0) * table.ld;
    for (int j = lane; j < width; j += threads) {
        float h = bf16_to_f32(x[j]);
        sum += h * h;
    }
    float inv = rsqrtf(reduce(sum, scratch) / width + 1e-6f);
    for (int j = lane; j < width; j += threads)
        put(dst, 0, j, bf16_to_f32(x[j]) * inv * bf16_to_f32(gain[j]));
}

__device__ float round_b(float v) { return bf16_to_f32(f32_to_bf16(v)); }
struct Winner {
    float score;
    int token;
};
__device__ Winner better(Winner a, Winner b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}
struct RecurrentWork {
    float raw[3 * rank_rnn];
    B state[rank_rnn], latent[rank_rnn];
    Winner partial[score_groups];
};

__global__ void rnn_project(RecurrentWork* work, Rows hidden, Rows context, const int* pos,
                            const int* previous, const B* embeddings, const B* weight,
                            const B* bias, int step, int width, int vocab, int ring) {
    int lane = threadIdx.x & 31, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= 3 * rank_rnn)
        return;
    const B* w = weight + row * (2 * rank_rnn + 2 * width);
    const int token = *previous;
    const B* emb = embeddings + ((unsigned)token < (unsigned)vocab ? token : 0) * rank_rnn;
    const B* conditioning = context.p + ((pos[0] - 1) & (ring - 1)) * context.ld;
    float recurrent = 0, fixed = 0;
    for (int j = lane; j < rank_rnn; j += 32) {
        if (step)
            recurrent += bf16_to_f32(work->state[j]) * bf16_to_f32(w[j]);
        recurrent += bf16_to_f32(emb[j]) * bf16_to_f32(w[rank_rnn + j]);
    }
    w += 2 * rank_rnn;
    for (int j = lane; j < width; j += 32) {
        fixed += get(hidden, step, j) * bf16_to_f32(w[j]);
        fixed += bf16_to_f32(conditioning[j]) * bf16_to_f32(w[width + j]);
    }
    for (int d = 16; d; d >>= 1) {
        recurrent += __shfl_xor(recurrent, d, 32);
        fixed += __shfl_xor(fixed, d, 32);
    }
    if (!lane)
        work->raw[row] = round_b(bf16_to_f32(bias[row]) + fixed + recurrent);
}
__global__ void rnn_gate(RecurrentWork* work, int step) {
    int i = threadIdx.x;
    float gate = round_b(1.f / (1.f + expf(-work->raw[i])));
    float update = round_b(round_b(1.f - gate) * round_b(tanhf(work->raw[rank_rnn + i])));
    float keep = step ? round_b(gate * bf16_to_f32(work->state[i])) : 0;
    work->state[i] = f32_to_bf16(keep + update);
    work->latent[i] = f32_to_bf16(tanhf(work->raw[2 * rank_rnn + i]));
}
// A wave reads one contiguous rank-256 vocabulary row (16 bytes per lane).
// Folded weights avoid rereading the 2304-wide target head seven times.
__global__ void score_fold(RecurrentWork* work, const B* weight, const B* bias, const float* base,
                           int vocab, float cap) {
    int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    __shared__ Winner winners[8];
    uint4 packed = reinterpret_cast<const uint4*>(work->latent)[lane];
    Winner best{-INFINITY, 0x7fffffff};
    for (int token = blockIdx.x * 8 + wave; token < vocab; token += gridDim.x * 8) {
        uint4 w = reinterpret_cast<const uint4*>(weight + token * rank_rnn)[lane];
        float dot = 0;
        for (int j = 0; j < 8; ++j)
            dot += bf16_to_f32(reinterpret_cast<const B*>(&w)[j]) *
                   bf16_to_f32(reinterpret_cast<const B*>(&packed)[j]);
        for (int d = 16; d; d >>= 1)
            dot += __shfl_xor(dot, d, 32);
        if (!lane) {
            float score = round_b(round_b(base[token]) + round_b(dot + bf16_to_f32(bias[token])));
            score = round_b(cap * tanhf(score / cap));
            best = better(best, {score, token});
        }
    }
    if (!lane)
        winners[wave] = best;
    __syncthreads();
    if (!threadIdx.x) {
        for (int j = 1; j < 8; ++j)
            best = better(best, winners[j]);
        work->partial[blockIdx.x] = best;
    }
}
__global__ void score_token(RecurrentWork* work, int groups, int* proposal) {
    int lane = threadIdx.x;
    Winner w = lane < groups ? work->partial[lane] : Winner{-INFINITY, 0x7fffffff};
    for (int j = lane + 32; j < groups; j += 32)
        w = better(w, work->partial[j]);
    for (int d = 16; d; d >>= 1)
        w = better(w, {__shfl_xor(w.score, d, 32), __shfl_xor(w.token, d, 32)});
    if (!lane)
        *proposal = w.token;
}
// The coupled walk's position (abi/rad_spechub.h): the best eight of the groups' winners are the
// shortlist Q is built over, and the next recurrent step reads the token drawn here. A group
// holds every 256th vocabulary row, so two of the true best eight share one only rarely; Q is
// whatever this kernel records, which is all the coupling needs to stay exact.
__global__ void score_couple(RecurrentWork* work, int groups, int* proposal, const int* seq_ids,
                             const RadMtpCoupleDraw* draw, RadMtpCoupleState* state, int round,
                             int vocab, float q_temp) {
    if (threadIdx.x)
        return;
    float sc[8];
    int id[8];
    for (int j = 0; j < 8; ++j) {
        sc[j] = -INFINITY;
        id[j] = 0x7fffffff;
    }
    for (int g = 0; g < groups; ++g) {
        Winner w = work->partial[g];
        for (int j = 0; j < 8; ++j) {
            if (!(w.score > sc[j] || (w.score == sc[j] && w.token < id[j])))
                continue;
            const Winner held{sc[j], id[j]};
            sc[j] = w.score;
            id[j] = w.token;
            w = held;
        }
    }
    for (int j = 0; j < 8; ++j)
        if (id[j] == 0x7fffffff)
            id[j] = -1;
    *proposal = rad_dflash_couple_step(sc, id, 8, q_temp, *draw, draw->card == seq_ids[0], round,
                                       vocab, id[0], state);
}
bool bweight(const RadTensor* t, int64_t size) {
    return t && t->dtype == RAD_BF16 && r4d_numel(t) == size && r4d_contig(t);
}
} // namespace
extern "C" int r4d_rad_inkling_draft_mix(const RadArgs* a, RadStream s) {
    Bank bank{};
    int n = r4d_geti_or(a, "n", 0), layer = r4d_geti_or(a, "query", -1), count = 0;
    if (n < 1 || n > 2304 || layer < 0 || layer > 3)
        return RAD_E_SHAPE;
    for (int j = 0; j < 4; ++j) {
        auto* t = r4d_opt(a, j);
        if (!matrix(t, n) || (j && t->shape[0] != count))
            return RAD_E_SHAPE;
        count = t->shape[0];
        bank.state[j] = rows(t);
    }
    auto *fuse = r4d_opt(a, 4), *gain = r4d_opt(a, 5), *pos = r4d_opt(a, 6), *dst = r4d_opt(a, 7);
    auto* slots = r4d_opt(a, 8);
    if (slots && (!ints(slots) || r4d_numel(slots) != count)) return RAD_E_SHAPE;
    if (!bweight(fuse, 16) || !bweight(gain, n) || !matrix(dst, n) ||
        (pos && (!ints(pos) || r4d_numel(pos) != count)) ||
        (pos ? !draft_width(dst->shape[0]) : dst->shape[0] != count))
        return RAD_E_SHAPE;
    hipLaunchKernelGGL(draft_mix, dim3(count), dim3(threads), 0, (hipStream_t)s, bank,
                       (const B*)fuse->data, (const B*)gain->data, rows(dst), n, layer,
                       pos ? (const int*)pos->data : nullptr, count, dst->shape[0],
                       slots ? (const int*)slots->data : nullptr);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int64_t r4d_rad_inkling_markov_scratch(const RadArgs*) { return std::max(sizeof(RecurrentWork), sizeof(inkling_tree::Work)); }
extern "C" int r4d_rad_inkling_markov(const RadArgs* a, RadStream s) {
    auto *hidden = r4d_opt(a, 0), *context = r4d_opt(a, 1), *logits = r4d_opt(a, 2),
         *pos = r4d_opt(a, 3), *ids = r4d_opt(a, 4), *embed = r4d_opt(a, 5), *proj = r4d_opt(a, 6),
         *bias = r4d_opt(a, 7), *fold = r4d_opt(a, 8), *fb = r4d_opt(a, 9), *out = r4d_opt(a, 10);
    int n = r4d_geti_or(a, "n", 0), v = r4d_geti_or(a, "vocab", 0);
    const int steps = hidden && hidden->rank == 2 ? hidden->shape[0] : 0;
    float cap = r4d_getf(a, "cap", 0);
    if (v < 1 || n < 1 || cap <= 0 || !matrix(hidden, n) || !draft_width(steps + 1) ||
        !matrix(context, n) || (!draft_width(context->shape[0]) || context->shape[0] <= steps) ||
        !logits || logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] != steps ||
        logits->shape[1] != v || logits->stride[1] != 1 || !ints(pos) || !ints(ids) ||
        !r4d_numel(pos) || !r4d_numel(ids) || !matrix(embed, rank_rnn) || embed->shape[0] < v ||
        !r4d_contig(embed) || !bweight(proj, 3LL * rank_rnn * (2 * rank_rnn + 2 * n)) ||
        !bweight(bias, 3 * rank_rnn) || !bweight(fold, int64_t(v) * rank_rnn) || !bweight(fb, v) ||
        !ints(out) || r4d_numel(out) < steps)
        return RAD_E_SHAPE;
    if (auto* parents = r4d_opt(a, 11)) {
        using namespace inkling_tree;
        const int nodes = int(r4d_numel(out));
        const float temp = r4d_getf(a, "tree_temp", 2.0f);
        // tree_floor: the least path probability a node past the first is proposed at; 0 is off.
        const float keep = r4d_getf(a, "tree_floor", 0.0f);
        const float least = keep > 0 ? logf(keep) : -INFINITY;
        // tree_short: score a shortlist taken once from the base scores, not the whole vocabulary
        // for every node (seven reads of the folded table a step). 0 is the full scan.
        const bool brief = r4d_geti_or(a, "tree_short", 0) != 0;
        if (n != E || v != V || steps != Depth || cap != Cap || !(temp > 0) || !(keep >= 0 && keep < 1) ||
            nodes < 1 || nodes > Nodes || !ints(parents) || r4d_numel(parents) != nodes ||
            !r4d_contig(hidden) || !r4d_contig(context) || !r4d_contig(logits))
            return RAD_E_SHAPE;
        if (!a->scratch || a->scratch_bytes < int64_t(sizeof(Work))) return RAD_E_NOMEM;
        auto* w = static_cast<Work*>(a->scratch);
        const auto stream = (hipStream_t)s;
        if (brief)
            hipLaunchKernelGGL(inkling_tree::shortlist, dim3(Groups, Depth), dim3(256), 0, stream, w,
                               (const B*)fb->data, (const float*)logits->data);
        for (int i = 0; i < nodes; ++i) {
            hipLaunchKernelGGL(inkling_tree::project, dim3(3*R/8), dim3(256), 0, stream, w,
                               (const B*)hidden->data, (const B*)context->data, (const B*)embed->data,
                               (const B*)proj->data, (const B*)bias->data, i, (const int*)ids->data,
                               (const int*)pos->data, int(context->shape[0]));
            hipLaunchKernelGGL(inkling_tree::gate, dim3(1), dim3(R), 0, stream, w, i);
            if (brief)
                hipLaunchKernelGGL(inkling_tree::score_short, dim3(Groups), dim3(256), 0, stream, w,
                                   (const B*)fold->data, (const B*)fb->data,
                                   (const float*)logits->data, i, keep > 0);
            else
                hipLaunchKernelGGL(inkling_tree::score, dim3(Groups), dim3(256), 0, stream, w,
                                   (const B*)fold->data, (const B*)fb->data,
                                   (const float*)logits->data, i, keep > 0);
            hipLaunchKernelGGL(inkling_tree::choose, dim3(1), dim3(Groups), 0, stream, w, i,
                               1.f/temp, (int*)out->data, (int*)parents->data, least);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (!a->scratch || a->scratch_bytes < int64_t(sizeof(RecurrentWork)))
        return RAD_E_NOMEM;
    auto *seq = r4d_opt(a, 12), *draws = r4d_opt(a, 13), *state = r4d_opt(a, 14);
    const float q_temp = r4d_getf(a, "q_temp", 1.0f);
    if (draws || state) {
        if (!seq || !ints(seq) || !r4d_numel(seq) || !draws || !state || !(q_temp > 0) ||
            steps > RAD_MTP_COUPLE_MAX_ROUNDS || draws->dtype != RAD_U32 ||
            state->dtype != RAD_U32 || !r4d_contig(draws) || !r4d_contig(state) ||
            r4d_numel(draws) != int64_t(RAD_MTP_COUPLE_DRAW_WORDS) || state->rank != 3 ||
            state->shape[0] < steps || state->shape[1] != 1 ||
            state->shape[2] != int64_t(RAD_MTP_COUPLE_STATE_WORDS))
            return RAD_E_SHAPE;
    }
    auto* work = static_cast<RecurrentWork*>(a->scratch);
    auto stream = (hipStream_t)s;
    int* tokens = static_cast<int*>(out->data);
    const int groups = std::min(score_groups, (v + 7) / 8);
    for (int i = 0; i < steps; ++i) {
        hipLaunchKernelGGL(rnn_project, dim3(3 * rank_rnn / 8), dim3(256), 0, stream, work,
                           rows(hidden), rows(context), (const int*)pos->data,
                           i ? tokens + i - 1 : (const int*)ids->data, (const B*)embed->data,
                           (const B*)proj->data, (const B*)bias->data, i, n, v, context->shape[0]);
        hipLaunchKernelGGL(rnn_gate, dim3(1), dim3(rank_rnn), 0, stream, work, i);
        hipLaunchKernelGGL(score_fold, dim3(groups), dim3(256), 0, stream, work,
                           (const B*)fold->data, (const B*)fb->data,
                           (const float*)logits->data + i * logits->stride[0], v, cap);
        if (state)
            hipLaunchKernelGGL(score_couple, dim3(1), dim3(32), 0, stream, work, groups,
                               tokens + i, (const int*)seq->data,
                               (const RadMtpCoupleDraw*)draws->data,
                               (RadMtpCoupleState*)state->data + i, i + 1, v, q_temp);
        else
            hipLaunchKernelGGL(score_token, dim3(1), dim3(32), 0, stream, work, groups, tokens + i);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_inkling_draft_embed(const RadArgs* a, RadStream s) {
    auto *ids = r4d_opt(a, 0), *table = r4d_opt(a, 1), *gain = r4d_opt(a, 2), *mask = r4d_opt(a, 3),
         *dst = r4d_opt(a, 4);
    int n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || !ints(ids) || !draft_width(r4d_numel(ids)) || !matrix(table, n) ||
        !bweight(gain, n) || !bweight(mask, n) || !matrix(dst, n) ||
        dst->shape[0] != r4d_numel(ids))
        return RAD_E_SHAPE;
    hipLaunchKernelGGL(draft_embed, dim3(dst->shape[0]), dim3(threads), 0, (hipStream_t)s,
                       (const int*)ids->data, rows(table), (const B*)gain->data,
                       (const B*)mask->data, rows(dst), n, int(table->shape[0]));
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int64_t r4d_rad_inkling_block_attn_scratch(const RadArgs* a) {
    return int64_t(16 * 64 * sizeof(Partial)) * r4d_geti_or(a, "heads", 0);
}
extern "C" int r4d_rad_inkling_block_attn(const RadArgs* a, RadStream s) {
    auto *q = r4d_opt(a, 0), *kv = r4d_opt(a, 1), *bt = r4d_opt(a, 2), *used = r4d_opt(a, 3),
         *cu = r4d_opt(a, 4), *y = r4d_opt(a, 5);
    int h = r4d_geti_or(a, "heads", 0), window = r4d_geti_or(a, "window", 0);
    if (h <= 0 || !matrix(q, h * 128) || !matrix(y, h * 128) || !draft_width(q->shape[0]) ||
        y->shape[0] != q->shape[0] || !kv || kv->rank != 4 || kv->dtype != RAD_BF16 ||
        kv->shape[2] <= 0 || kv->shape[1] <= 0 || h % kv->shape[1] || kv->shape[3] != 256 ||
        kv->stride[2] != 256 || !ints(bt) || bt->rank != 2 || !ints(used) || r4d_numel(used) != 1 ||
        !ints(cu) || r4d_numel(cu) != 2)
        return RAD_E_SHAPE;
    const int block = q->shape[0];
    const bool tiled = kv->shape[2] % 16 == 0;
    int keys = a->kv_used_max_h > 0 ? a->kv_used_max_h : 4096;
    if (window)
        keys = std::min(keys, window + block);
    int splits = tiled ? std::clamp((keys + 63) / 64, 1, 64) : (window ? 4 : 16);
    if (!a->scratch || a->scratch_bytes < int64_t(block * h * splits * sizeof(Partial)))
        return RAD_E_NOMEM;
    auto* partial = static_cast<Partial*>(a->scratch);
    if (tiled) {
        R4dKernel<&attention_prefill<true>>::launch(false, dim3(h, 1, splits), dim3(32),
                           (hipStream_t)s, rows(q), Rows{}, Rows{}, nullptr, (const B*)kv->data,
                           kv->stride[0], kv->stride[1], (const int*)bt->data,
                           (const int*)used->data, rows(y), block, h / int(kv->shape[1]), 0, window,
                           int(kv->shape[2]), partial, nullptr);
    } else {
        R4dKernel<&attention<true, true>>::launch(false, dim3(h, block, splits), dim3(128),
                           (hipStream_t)s, rows(q), Rows{}, Rows{}, nullptr, (const B*)kv->data,
                           kv->stride[0], kv->stride[1], (const int*)bt->data, int(bt->stride[0]),
                           (const int*)used->data, (const int*)cu->data, 1, rows(y), window, 128,
                           h / int(kv->shape[1]), 0, 0, int(kv->shape[2]), partial);
    }
    R4dKernel<&merge_attention>::launch(false, dim3(h, block), dim3(128), (hipStream_t)s, partial,
                       rows(y), splits);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
