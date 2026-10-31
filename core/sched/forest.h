/* Fixed-budget forest metadata and selected-path ownership. These helpers are
 * shared by host validation and device-side construction; they do not enable a
 * tree in BatchBuilder until the architecture/commit path supports it. */
#pragma once
#include <cstdint>
#include <climits>

#if defined(__HIPCC__)
#define RAD_FOREST_HD __host__ __device__
#else
#define RAD_FOREST_HD
#endif

namespace rad {
constexpr int kForestMaxNodes = 16;
struct ForestLayout {
    uint64_t sequence = 0, generation = 0;
    int32_t count = 0, prefix = 0;
    int32_t parent[kForestMaxNodes] = {};
    int32_t depth[kForestMaxNodes] = {};
    int32_t position[kForestMaxNodes] = {};
    // Physical cache slots supplied by the owning KV group. Never derive RoPE
    // positions or causal visibility from these addresses.
    int32_t kv_slot[kForestMaxNodes] = {};
    uint32_t ancestry[kForestMaxNodes] = {};
};
struct ForestSelection {
    uint64_t sequence = 0, generation = 0;
    int32_t count = 0;
    int32_t node[kForestMaxNodes] = {};
    int32_t source_slot[kForestMaxNodes] = {};
    int32_t position[kForestMaxNodes] = {};
    uint32_t mask = 0;
};

// Node zero is the query anchor, not the already-committed recurrent anchor.
// Children are parent-before-child; all other roots are refused. No output
// mutation on invalid input, including duplicate physical slots and overflow.
RAD_FOREST_HD inline bool forest_layout(const int32_t* parents, const int32_t* slots,
        int count, int budget, int32_t prefix, uint64_t sequence, uint64_t generation,
        ForestLayout* out) {
    if (!parents || !slots || !out || (budget != 8 && budget != 16) ||
        count < 1 || count > budget || prefix < 0 || parents[0] != -1) return false;
    ForestLayout next{};
    next.sequence=sequence;next.generation=generation;next.count=count;next.prefix=prefix;
    for (int i=0;i<count;++i) {
        const int p=parents[i];
        if ((i && (p<0 || p>=i)) || slots[i]<0) return false;
        for (int j=0;j<i;++j) if(slots[j]==slots[i]) return false;
        const int d=i ? next.depth[p]+1 : 0;
        if(prefix>INT32_MAX-d)return false;
        next.parent[i]=p;next.depth[i]=d;next.position[i]=prefix+d;next.kv_slot[i]=slots[i];
        next.ancestry[i]=(i ? next.ancestry[p] : 0u)|(1u<<i);
    }
    *out=next;return true;
}

// The expected identity must come from the active scheduler request, not from
// the proposal being checked. `keep` applies an EOS/stop/cap truncation in path
// order. -1 leaf rolls back the complete round; no rejected sibling is retained.
RAD_FOREST_HD inline bool forest_select(const ForestLayout& tree, int leaf, int keep,
        uint64_t sequence, uint64_t generation, ForestSelection* out) {
    if (!out || tree.count<1 || tree.count>kForestMaxNodes || leaf < -1 ||
        leaf>=tree.count || keep<0 || tree.sequence!=sequence || tree.generation!=generation)
        return false;
    int reverse[kForestMaxNodes], n=0;
    for (int node=leaf;node>=0;) {
        if (n>=tree.count) return false;
        const int p=tree.parent[node];
        if ((node==0 && p!=-1) || (node>0 && (p<0 || p>=node))) return false;
        reverse[n++]=node;node=p;
    }
    ForestSelection selected{};selected.sequence=sequence;selected.generation=generation;
    selected.count=keep<n ? keep : n;
    for (int i=0;i<selected.count;++i) {
        const int node=reverse[n-1-i];
        // Validate the consumed fields even if a stale/corrupt packet bypassed
        // construction. Source and position must describe this exact path.
        if(tree.kv_slot[node]<0 || tree.depth[node]!=i || tree.prefix<0 ||
           tree.prefix>INT32_MAX-i || tree.position[node]!=tree.prefix+i) return false;
        const uint32_t expected=selected.mask|(1u<<node);
        if(tree.ancestry[node]!=expected)return false;
        for(int j=0;j<i;++j)if(selected.source_slot[j]==tree.kv_slot[node])return false;
        selected.node[i]=node;selected.source_slot[i]=tree.kv_slot[node];
        selected.position[i]=tree.position[node];selected.mask=expected;
    }
    *out=selected;return true;
}
} // namespace rad
#undef RAD_FOREST_HD
