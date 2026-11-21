// Replay the production chain and tree proposal kernels on captured target prefixes.
#include "r4d_common.h"
#include "rad_plugin.h"

extern "C" int r4d_rad_inkling_markov(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_inkling_markov_scratch(const RadArgs*);
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int Depth = 7, Nodes = 15, E = 2304, R = 256, V = 200058;
using B = uint16_t;
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
template<typename T> class Buffer {
  public:
    T* ptr;
    size_t count;
    explicit Buffer(size_t n) : count(n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(ptr); }
    void read(const std::string& path, int64_t offset = 0) {
        std::ifstream in(path, std::ios::binary);
        std::vector<T> host(count);
        if (!in.seekg(offset).read(reinterpret_cast<char*>(host.data()), count * sizeof(T)))
            throw std::runtime_error("short input: " + path);
        check(hipMemcpy(ptr, host.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
};

RadTensor tensor(void* ptr, uint32_t dtype, std::initializer_list<int> shape) {
    RadTensor t{};
    t.data = ptr;
    t.dtype = dtype;
    t.rank = shape.size();
    int stride = 1;
    for (int i = t.rank-1; i >= 0; --i) {
        t.shape[i] = shape.begin()[i];
        t.stride[i] = stride;
        stride *= t.shape[i];
    }
    return t;
}
} // namespace

// Manifest on stdin: archive, five plane offsets, then one row per recorded query:
// request, path prefix of dump files (through "-query-"), step, anchor position, anchor ID.
// TSV on stdout: request, step, microseconds (chain, 7/11/15 nodes), then 15 (parent,token) pairs.
int main(int argc, char** argv) try {
    if (argc > 2) throw std::runtime_error("usage: tree-bench [proposal-temperature]");
    float temperature = argc == 2 ? std::stof(argv[1]) : 1.f;
    if (!(temperature > 0) || !std::isfinite(temperature))
        throw std::runtime_error("proposal temperature must be positive and finite");
    std::string archive;
    int64_t wo[5];
    if (!(std::cin >> archive >> wo[0] >> wo[1] >> wo[2] >> wo[3] >> wo[4])) return 1;
    Buffer<B> embed(V*R), proj(3*R*(2*E+2*R)), bias(3*R), fold(V*R), fb(V);
    embed.read(archive, wo[0]); proj.read(archive, wo[1]); bias.read(archive, wo[2]);
    fold.read(archive, wo[3]); fb.read(archive, wo[4]);
    Buffer<B> hidden(Depth*E), context(16*E);
    Buffer<float> base(Depth*V);
    Buffer<int> proposal(Nodes), parents(Nodes);
    Buffer<int> position(1), anchor_id(1), output(Depth);
    RadTensor tensors[] = {
        tensor(hidden.ptr, RAD_BF16, {Depth,E}), tensor(context.ptr, RAD_BF16, {16,E}),
        tensor(base.ptr, RAD_F32, {Depth,V}), tensor(position.ptr, RAD_I32, {1}),
        tensor(anchor_id.ptr, RAD_I32, {1}), tensor(embed.ptr, RAD_BF16, {V,R}),
        tensor(proj.ptr, RAD_BF16, {3*R,2*(E+R)}), tensor(bias.ptr, RAD_BF16, {3*R}),
        tensor(fold.ptr, RAD_BF16, {V,R}), tensor(fb.ptr, RAD_BF16, {V}),
        tensor(output.ptr, RAD_I32, {1,Depth}), RadTensor{}};
    RadParam params[] = {RAD_INT("n", E), RAD_INT("vocab", V), RAD_F64("cap", 30), RAD_F64("tree_temp", temperature)};
    RadArgs args{};
    args.t = tensors;
    args.n_t = 11;
    args.p = params;
    args.n_p = std::size(params);
    args.scratch_bytes = r4d_rad_inkling_markov_scratch(&args);
    Buffer<uint8_t> scratch(args.scratch_bytes);
    args.scratch = scratch.ptr;
    hipEvent_t start, stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    std::string request, prefix;
    int step, pos, anchor;
    while (std::cin >> request >> prefix >> step >> pos >> anchor) {
        if (anchor < 0 || anchor >= V) throw std::runtime_error("invalid anchor");
        hidden.read(prefix+"output_hidden.bin");
        context.read(prefix+"dspark.conditioning.bin");
        check(hipMemcpy(position.ptr,&pos,sizeof(pos),hipMemcpyHostToDevice));
        check(hipMemcpy(anchor_id.ptr,&anchor,sizeof(anchor),hipMemcpyHostToDevice));
        base.read(prefix+"dspark.base_logits.bin");
        // Alternate the order across anchors. Each mode gets one warm-up and three samples.
        const int budgets[] = {0, 7, 11, Nodes};
        float times[4][3]{};
        int tree_tokens[Nodes], tree_parents[Nodes];
        for (int i = -1; i < 3; ++i) {
            for (int trial = 0; trial < 4; ++trial) {
                int mode = (step + i + 1 + trial) % 4;
                check(hipEventRecord(start));
                const int nodes = budgets[mode];
                tensors[10] = tensor(nodes ? proposal.ptr : output.ptr, RAD_I32, {1, nodes ? nodes : Depth});
                tensors[11] = nodes ? tensor(parents.ptr, RAD_I32, {1,nodes}) : RadTensor{};
                args.n_t = nodes ? 12 : 11;
                if (r4d_rad_inkling_markov(&args, nullptr) != RAD_OK)
                    throw std::runtime_error("production proposer failed");
                check(hipGetLastError());
                check(hipEventRecord(stop));
                check(hipEventSynchronize(stop));
                if (i >= 0) check(hipEventElapsedTime(&times[mode][i], start, stop));
                if (budgets[mode] == Nodes && i == 2) {
                    check(hipMemcpy(tree_tokens, proposal.ptr, sizeof(tree_tokens), hipMemcpyDeviceToHost));
                    check(hipMemcpy(tree_parents, parents.ptr, sizeof(tree_parents), hipMemcpyDeviceToHost));
                }
            }
        }
        for (auto& samples : times) std::sort(samples, samples+3);
        int ids[Depth], expected[Depth];
        std::ifstream captured(prefix+"dspark.tokens.bin", std::ios::binary);
        if (!captured.read(reinterpret_cast<char*>(expected),sizeof(expected)))
            throw std::runtime_error("missing GPU proposals");
        check(hipMemcpy(ids,output.ptr,sizeof(ids),hipMemcpyDeviceToHost));
        if (!std::equal(ids, ids+Depth, expected)) throw std::runtime_error("chain mismatch");
        std::cout << request << '\t' << step;
        for (auto& samples : times) std::cout << '\t' << samples[1] * 1000;
        for (int n = 0; n < Nodes; ++n)
            std::cout << '\t' << tree_parents[n] << '\t' << tree_tokens[n];
        std::cout << '\n';
    }
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
