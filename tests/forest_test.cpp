#include "rad_test.h"
#include "sched/forest.h"
#include <algorithm>
#include <cstring>
#include <vector>
using namespace rad;

TEST(forest_depth_and_visibility_are_independent_of_physical_slots) {
    int32_t parents[]={-1,0,1,2,3,4,5,5};
    int32_t slots[]={91,7,108,9,3,45,12,1};
    ForestLayout tree;
    CHECK(forest_layout(parents,slots,8,8,2048,17,99,&tree));
    CHECK_EQ(tree.position[6],2054);CHECK_EQ(tree.position[7],2054);
    CHECK_EQ(tree.ancestry[6],127u);CHECK_EQ(tree.ancestry[7],191u);
    ForestSelection selected;
    CHECK(forest_select(tree,7,16,17,99,&selected));
    CHECK_EQ(selected.count,7);CHECK_EQ(selected.node[6],7);CHECK_EQ(selected.source_slot[6],1);
    CHECK_EQ(selected.mask,191u);
    CHECK(forest_select(tree,7,3,17,99,&selected));
    CHECK_EQ(selected.count,3);CHECK_EQ(selected.mask,7u);
    CHECK(forest_select(tree,-1,16,17,99,&selected));
    CHECK_EQ(selected.count,0);CHECK_EQ(selected.mask,0u);
}

TEST(forest_sixteen_row_budget_and_position_boundary) {
    int32_t parents[16],slots[16];
    for(int i=0;i<16;++i){parents[i]=i-1;slots[i]=31-i;}
    ForestLayout tree;ForestSelection selected;
    CHECK(!forest_layout(parents,slots,16,8,0,1,1,&tree));
    CHECK(forest_layout(parents,slots,16,16,INT32_MAX-15,1,1,&tree));
    CHECK(forest_select(tree,15,16,1,1,&selected));
    CHECK_EQ(selected.count,16);CHECK_EQ(selected.mask,65535u);
    CHECK_EQ(selected.position[15],INT32_MAX);
    CHECK(!forest_layout(parents,slots,16,16,INT32_MAX-14,1,1,&tree));
}

TEST(forest_rejects_stale_ownership_and_invalid_metadata_without_output_writes) {
    int32_t parents[]={-1,0,1},slots[]={3,8,1};
    ForestLayout tree;
    CHECK(forest_layout(parents,slots,3,8,42,17,99,&tree));
    ForestSelection selected{};selected.sequence=123;auto before=selected;
    CHECK(!forest_select(tree,2,16,18,99,&selected));
    CHECK(!forest_select(tree,2,16,17,100,&selected));
    CHECK(!forest_select(tree,3,16,17,99,&selected));
    CHECK(!forest_select(tree,2,-1,17,99,&selected));
    tree.ancestry[2]=3;
    CHECK(!forest_select(tree,2,16,17,99,&selected));
    CHECK_EQ(std::memcmp(&selected,&before,sizeof(selected)),0);
    auto original=tree;
    for(int bad : {-2,1,2}) {
        parents[1]=bad;
        CHECK(!forest_layout(parents,slots,3,8,42,17,99,&tree));
        CHECK_EQ(std::memcmp(&tree,&original,sizeof(tree)),0);
    }
    parents[1]=0;slots[2]=slots[0];
    CHECK(!forest_layout(parents,slots,3,8,42,17,99,&tree));
    slots[2]=1;
    CHECK(!forest_layout(parents,slots,3,8,INT32_MAX,17,99,&tree));
    CHECK(!forest_layout(parents,slots,3,12,42,17,99,&tree));
}

TEST(forest_all_eight_node_parent_before_child_topologies_and_path_cuts) {
    int32_t parents[8]={-1},slots[8]={90,12,4,51,33,108,7,0};
    int cases=0;
    auto visit=[&](auto&& self,int at)->void {
        if(at<8) {
            for(int p=0;p<at;++p){parents[at]=p;self(self,at+1);}
            return;
        }
        ForestLayout tree;CHECK(forest_layout(parents,slots,8,8,2048,1,2,&tree));
        for(int leaf=0;leaf<8;++leaf) {
            std::vector<int> reverse;
            for(int p=leaf;p>=0;p=parents[p])reverse.push_back(p);
            for(int cut=0;cut<=8;++cut) {
                ForestSelection selection;CHECK(forest_select(tree,leaf,cut,1,2,&selection));
                CHECK_EQ(selection.count,std::min(cut,(int)reverse.size()));
                for(int i=0;i<selection.count;++i) {
                    CHECK_EQ(selection.node[i],reverse[reverse.size()-1-i]);
                    CHECK_EQ(selection.position[i],2048+i);
                }
            }
        }
        ++cases;
    };
    visit(visit,1);CHECK_EQ(cases,5040);
}

RAD_TEST_MAIN()
