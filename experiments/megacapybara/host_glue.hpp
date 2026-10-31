// Reconstructed MC1.38 host protocols, not upstream source or an engine class ABI.
// Upstream MIT notice: recovered-v1.38/LICENSE.MegaCapybara.txt.
#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mc_glue {
using Word = std::uintptr_t;
struct Request {
    std::int32_t slot, anchor, position;
    float divisor, nucleus;
    std::uint32_t opaque14;
    std::uint64_t key;
    std::uint64_t opaque20;
};
static_assert(sizeof(Request)==40 && offsetof(Request,key)==24);
// Names for planes3/4 remain provisional until their host and kernel consumers
// have been checked together. This is a wire carrier, not the original C++ type.
struct DraftTable { std::array<std::int32_t,15> anchor, position, slot, plane3, plane4, source_row; };
static_assert(sizeof(DraftTable)==360);
struct ForestKids { std::array<double,16> mass;std::array<int,16> order;int depth;int reserved; };
struct Frontier { double mass;int node;int next; };
static_assert(sizeof(ForestKids)==200 && sizeof(Frontier)==16);
// Native host forest child law. Its FP64 exp/normalization differs from the
// FP32 GPU tree builder. Reach mass multiplies Q before division, in that order.
inline void make_children(std::span<const float,16> scores,double factor,double reach,
    int node,int depth,ForestKids& kids,std::vector<Frontier>& heap) {
    std::array<double,16> weights{};double largest=-1.e300,total=0;
    for(float x:scores) largest=std::max(largest,double(x)*factor);
    for(int i=0;i<16;++i){weights[i]=std::exp(double(scores[i])*factor-largest);total+=weights[i];kids.order[i]=i;}
    std::stable_sort(kids.order.begin(),kids.order.end(),[&](int a,int b){return weights[a]>weights[b];});
    for(int i=0;i<16;++i)kids.mass[i]=(weights[kids.order[i]]*reach)/total;
    kids.depth=depth;
    heap.push_back({kids.mass[0],node,0});
    std::push_heap(heap.begin(),heap.end(),[](const Frontier&a,const Frontier&b){return a.mass<b.mass;});
}
enum class Op { propose, pairs, copy, event, wait, context, forward, splits, norm, norm35, head, argmax, argmax35, topk,
                history, commit_state, compact, compact35, history_rows, history_one };
// Copy kinds retain observed CUDA values as protocol data: 1=host->device,
// 2=device->host, 4=infer direction. Backend adapters must translate these values.
struct DraftBuffers {
    Word self, decoder_stream, context_stream, context_ready, target_ready, proposal_ready;
    Word scores, ids, features, previous_book, candidate_book, token_map, table, lattice;
    Word host_lattice, host_ids, device_ids;
};
template<class Backend> void tree_scores(Backend& b,const DraftBuffers& d,Word requests,int sequences) {
    b.emit(Op::propose,d.self,requests,sequences,1);
    b.emit(Op::pairs,d.scores,d.ids,d.features,d.previous_book,d.candidate_book,d.token_map,d.table,d.lattice,d.decoder_stream,sequences);
    b.emit(Op::copy,d.host_lattice,d.lattice,Word(sequences)*7*16*16*4,2,d.decoder_stream);
    b.emit(Op::copy,d.host_ids,d.device_ids,Word(sequences)*7*16*4,2,d.decoder_stream);
    b.emit(Op::event,d.proposal_ready,d.decoder_stream);
}
struct ContextUpdate {
    Word self, decoder_stream, context_stream, target_ready, context_ready, table_device, table_host_ring;
    std::uint32_t* staging_counter;
};
// Original direct context path; graph capture/cache/retry for <=64 rows is separate.
template<class Backend> void context_update_direct(Backend& b,const ContextUpdate& d,int rows,int sequences,int stride,int mode) {
    b.emit(Op::event,d.target_ready,d.decoder_stream);
    b.emit(Op::wait,d.context_stream,d.target_ready,0);
    const auto slot=(*d.staging_counter)++ & 255u;
    b.emit(Op::copy,d.table_device,d.table_host_ring+slot*360,360,1,d.context_stream);
    b.emit(Op::context,d.self,rows,sequences,stride,1,mode);
    b.emit(Op::event,d.context_ready,d.context_stream);
}
struct LayerContext { Word key, value; };
template<class Backend> void snapshot_context(Backend& b,const DraftBuffers& d,
    std::span<const LayerContext> layers,int slot,Word snapshot,bool restore) {
    b.emit(Op::event,d.context_ready,d.context_stream);
    b.emit(Op::wait,d.decoder_stream,d.context_ready,0);
    for (const auto& layer:layers) {
        const Word key=layer.key+Word(slot)*0x400000, value=layer.value+Word(slot)*0x400000;
        b.emit(Op::copy,restore?key:snapshot,restore?snapshot:key,0x400000,4,d.decoder_stream);
        b.emit(Op::copy,restore?value:snapshot+0x400000,restore?snapshot+0x400000:value,0x400000,4,d.decoder_stream);
        snapshot+=0x800000;
    }
}
struct VerifyBuffers {
    Word self, stream, residual, norm_weight, quant, quant_scale, logits;
    Word argmax_device, argmax_host;
    Word tree_prefix_device, tree_prefix_host, tree_pair_device, tree_pair_host, tree_ids_device, tree_ids_host;
    Word penalty_host, penalty_device, seen, max_score, scores_device, ids_device, candidates_host, row_map;
    int hidden, vocabulary, weight_rows, weight_cols, split_limit, norm_mode, capacity;
    Word seen_stride;
};
template<class Backend> void enqueue_verify(Backend& b,const VerifyBuffers& v,int sequences,int stride,
    bool candidates,int rows,bool tree_outputs,int split_count) {
    b.emit(Op::forward,v.self,rows,1,1,stride);
    b.emit(Op::splits,v.weight_cols,v.weight_rows,v.split_limit);
    b.emit(v.hidden==2048?Op::norm35:Op::norm,v.residual,v.norm_weight,v.quant,v.quant_scale,rows,
        split_count>1?v.logits:0,split_count>1?Word(rows)*v.vocabulary:0,0,0,v.stream,1,v.norm_mode);
    b.emit(Op::head,v.self,v.logits,rows,0,rows);
    b.emit(v.hidden==2048?Op::argmax35:Op::argmax,v.logits,v.argmax_device,rows,v.vocabulary,v.stream);
    b.emit(Op::copy,v.argmax_host,v.argmax_device,Word(rows)*4,2,v.stream);
    if (tree_outputs) {
        b.emit(Op::copy,v.tree_prefix_host,v.tree_prefix_device,0xc0,2,v.stream);
        b.emit(Op::copy,v.tree_pair_host,v.tree_pair_device,0x1c00,2,v.stream);
        b.emit(Op::copy,v.tree_ids_host,v.tree_ids_device,0x1c0,2,v.stream);
    }
    if (candidates) {
        b.emit(Op::copy,v.penalty_device,v.penalty_host,Word(sequences)*12,1,v.stream);
        b.emit(Op::topk,v.logits,v.seen,v.penalty_device,v.vocabulary,v.max_score,v.scores_device,v.ids_device,v.stream,rows,v.row_map,stride,v.seen_stride);
        b.emit(Op::copy,v.candidates_host,v.scores_device,Word(rows)*256,2,v.stream);
        b.emit(Op::copy,v.candidates_host+Word(v.capacity)*256,v.ids_device,Word(rows)*256,2,v.stream);
    }
}
struct KvPlane { Word data;int row_bytes; };
struct ForestCommit {
    Word self, table_device, stream, taps;
    Word tap_row_bytes, kv_layer_stride;
    int groups, context_capacity;
    bool model35;
    std::uint32_t* staging_counter;
    std::span<int> staging; // Four banks of15 sequences x16 indices.
    unsigned char* forest_pending;
};
template<class Backend> void commit_forest(Backend& b,const ForestCommit& d,
    std::span<const int*const> paths,std::span<const int> accepted,
    std::span<const int> sequence_offsets,std::span<const KvPlane> planes) {
    // Input paths must already satisfy the native parent/path validation. This
    // helper emits the successful commit protocol; it does not model exceptions.
    const auto sequences=paths.size();
    const Word bank=((*d.staging_counter)++ & 3u)*240;
    for(std::size_t s=0;s<sequences;++s)
        std::copy_n(paths[s],accepted[s],d.staging.data()+bank+s*16);
    b.emit(Op::copy,d.table_device+0x694,reinterpret_cast<Word>(d.staging.data()+bank),sequences*64,1,d.stream);
    if(d.taps)for(std::size_t s=0;s<sequences;++s)for(int j=1;j<accepted[s];++j)
        if(paths[s][j]!=j)b.emit(Op::copy,d.taps+Word(sequence_offsets[s]+j)*d.tap_row_bytes,
            d.taps+Word(sequence_offsets[s]+paths[s][j])*d.tap_row_bytes,d.tap_row_bytes,3,d.stream);
    // The native callback sees selected hidden taps before recurrent/KV commit.
    b.emit(Op::history);
    *d.forest_pending=0;
    b.emit(Op::commit_state,d.self,reinterpret_cast<Word>(accepted.data()));
    for(const auto& plane:planes)b.emit(d.model35?Op::compact35:Op::compact,
        plane.data,plane.row_bytes,d.groups,d.context_capacity,d.table_device,d.kv_layer_stride,d.stream,sequences);
}
template<class Backend> void commit_history_rows(Backend& b,Word drafter,int sequences,Word offsets,
    int longest,Word slots,Word positions,Word histories) {
    b.emit(Op::history_rows,drafter,sequences,offsets,longest,slots,positions,histories);
}
template<class Backend> void commit_history_one(Backend& b,Word drafter,int count,int position) {
    b.emit(Op::history_one,drafter,count,position);
}
} // namespace mc_glue
