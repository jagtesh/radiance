// Historical ABI30 forest integration tests. Superseded by upstream native tree tests on ABI37.
// Retained as research evidence; not part of the active test build.
TEST(forest_scheduler_rejection_at_each_node_preserves_next_round_coordinates) {
    const int32_t tokens[]={20,21,22,23,24,25,26};
    const int32_t parents[]={-1,0,1,2,3,4,5,5};
    for(int leaf=0;leaf<8;++leaf){
        Fixture f;f.build();f.cfg.n_spec=7;f.cfg.dflash_mode="forest";
        f.cfg.dflash_tree_nodes=8;CHECK_OK(f.start());
        const auto id=f.submit(32,64);REQUIRE(f.sch.step()!=nullptr);f.commit_plain(11);
        Request* req=f.sch.find(id);REQUIRE(req!=nullptr);
        const auto prefix=req->n_computed;const auto output=req->output.size();
        CHECK_OK(f.sch.set_tree_draft(id,tokens,parents,7,prefix,output));
        REQUIRE(f.sch.step()!=nullptr);REQUIRE(f.sch.plan().spec_is_tree);
        int32_t selected=leaf,accepted=leaf==7?6:leaf,bonus=99;
        Scheduler::StepResult result;result.n_seq=1;result.selected_leaf=&selected;
        result.n_accepted=&accepted;result.token=&bonus;CHECK_OK(f.sch.commit(result));
        REQUIRE_EQ(req->output.size(),output+accepted+1);
        for(int j=0;j<accepted;++j)
            CHECK_EQ(req->output[output+j],tokens[leaf==7&&j==5?6:j]);
        CHECK_EQ(req->output.back(),bonus);CHECK_EQ(req->n_computed,prefix+accepted+1);
        CHECK_OK(f.sch.set_tree_draft(id,tokens,parents,7,req->n_computed,req->output.size()));
        const RadBatch* next=f.sch.step();REQUIRE(next!=nullptr);
        CHECK(f.sch.plan().spec_is_tree);
        CHECK_EQ(((const int32_t*)next->token_ids)[0],bonus);
        CHECK_EQ(((const int32_t*)next->positions)[0],prefix+accepted+1);
        selected=0;accepted=0;CHECK_OK(f.sch.commit(result));
    }
}

TEST(forest_scheduler_cancelled_inflight_tree_releases_only_after_commit) {
    for(bool reap:{false,true}){
        Fixture f;f.build();f.cfg.n_spec=7;f.cfg.dflash_mode="forest";
        f.cfg.dflash_tree_nodes=8;CHECK_OK(f.start());
        const auto free=f.kv.free_blocks(0);
        const auto id=f.submit(32,64);REQUIRE(f.sch.step()!=nullptr);f.commit_plain(11);
        Request* req=f.sch.find(id);REQUIRE(req!=nullptr);
        const auto prefix=req->n_computed;const auto output=req->output.size();
        const int32_t tokens[]={20,21,22,23,24,25,26};
        const int32_t parents[]={-1,0,1,2,3,4,5,5};
        CHECK_OK(f.sch.set_tree_draft(id,tokens,parents,7,prefix,output));
        REQUIRE(f.sch.step()!=nullptr);REQUIRE(f.sch.plan().spec_is_tree);
        const auto held=f.kv.free_blocks(0);CHECK(held<free);
        CHECK_OK(f.sch.cancel(id));if(reap)CHECK_OK(f.sch.reap(id));
        CHECK_EQ(f.kv.free_blocks(0),held);
        int32_t accepted=6,selected=7,bonus=99;
        Scheduler::StepResult result;result.n_seq=1;result.selected_leaf=&selected;
        result.n_accepted=&accepted;result.token=&bonus;CHECK_OK(f.sch.commit(result));
        CHECK_EQ(f.kv.free_blocks(0),free);
        if(!reap){REQUIRE(f.sch.find(id)!=nullptr);CHECK_EQ(f.sch.find(id)->output.size(),output);}
        CHECK(f.sch.set_tree_draft(id,tokens,parents,7,prefix,output)!=RAD_OK);
        // Reusing the released slot must not carry the cancelled tree topology.
        (void)f.submit(16,16);const RadBatch* next=f.sch.step();REQUIRE(next!=nullptr);
        CHECK(!f.sch.plan().spec_is_tree);CHECK(next->spec_parent==nullptr);f.commit_plain();
    }
}
