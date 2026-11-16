# Mutation review of the 2026-11-16 test-first fixes

Cleanup note (2026-11-16): completed scratch/build directories were removed. Retained text receipts are under `docs/audits/evidence/2026-11-16/`, mirroring original scratch-relative paths.

An adversarial check of the claim behind each fix: "the test fails without the fix and passes
with it". Done in a separate worktree at 1aa41d4a, with its own CMake build
(`runtime/scratch/mutation-review/build`, HIP on, gfx1201, tests on) and its own cargo target
dir. Nothing touched `build/`, the running manager or its workers. Every C++ test ran on the host
backend (`ROCR_VISIBLE_DEVICES=99`), one binary at a time. Card tests were read, not run.

Method: for each fix, the non-test change was taken out of the tree (a literal revert where the
patch still applied, otherwise a hand edit back to the behaviour before the fix). The fix's test
was run, then the fix was put back and the test run again. Where it was useful I also tried one
or more plausible wrong fixes. Logs: `runtime/scratch/mutation-review/logs/<label>.log`.

Baselines (fixes in): `cargo test --workspace` 46 unit + 46 e2e + 9 router + 7 mcp, all pass.
config_test (84 cases), mempress_agent_test (20), mempress_host_test (16),
manager_contract_test (8), manager_protocol_test (7), mempress_fsm_test (3) and
stop_signal_test (5) all pass, with no skips. The fix-specific cases in sched_test, mem_test,
harness_test, engine_e2e_test and avx_check_general pass too.

## Results

"Mutation" means the fix was taken out, or a wrong fix was put in (marked *wrong fix*).

| Commit | Test | Mutation | Without fix | With fix | Verdict |
|---|---|---|---|---|---|
| 86e806e9 C32 | stop_signal_test a_second_sigterm_during_the_exit_save_does_not_kill_the_save | stop_signal.cpp as at 86e806e9^ (SA_RESETHAND) | FAIL: "the saving process: killed by signal 15", adoptable -1 vs 8 | PASS | SOLID |
| 86e806e9 | stop_signal_test a_second_sigterm_while_draining_does_not_cost_the_save | revert; *wrong fix*: ignore repeats only while saving | FAIL both: "the draining process: killed by signal 15" | PASS | SOLID |
| 86e806e9 | stop_signal_test a_save_past_its_bound_ends_the_process_and_leaves_nothing_adoptable | revert; *wrong fix*: no watchdog | FAIL: "killed by signal 15 after 5 ms"; wrong fix: "still running at the deadline", ms < 3000 | PASS (exit 75, 386 ms) | SOLID |
| 86e806e9 | stop_signal_test a_save_cut_by_sigkill_*, a_second_sigint_outside_the_save_still_kills | revert | PASS (stated as guards) | PASS | guards, as described |
| 86e806e9 | (gap) Engine::serve's `stopsig::SaveScope` (core/engine.cpp:2263) | not run | no test links Engine with signals; stop_signal_test recreates the stop sequence itself. Deleting the SaveScope from engine.cpp would pass every test (from reading the code) | n/a | WEAK wiring: the bound and the SIGINT-ignore during the real save are not tested |
| 86e806e9 | mempress_host_test kv_save_a_save_its_reader_consumed_and_never_replaced_is_not_adopted_as_complete | filter off (`if (false && f->shm_)`); *wrong fix*: drop holed records but not the entries below them on their chain | FAIL: em.size 5 vs 2, consumed 0 vs 3, snaps 2 vs 1; wrong fix: 3 vs 2 | PASS (60 checks) | SOLID |
| 86e806e9 | manager e2e a_stopping_worker_is_signalled_once_and_overlapping_stops_wait_for_its_save | `first = true` (always signal); *wrong fix*: signal again but keep the first deadline | FAIL: "signalled more than once" (both) | PASS | SOLID (log count backed by exit code 0 and a complete adopted save) |
| 86e806e9 | manager e2e a_worker_hung_in_its_save_is_killed_at_the_first_stops_deadline_and_its_save_is_abandoned | same two; and `complete` ignoring consumed_bytes | FAIL (e2e.rs:656); complete: `true` vs `false` (e2e.rs:673) | PASS | SOLID. Its timing window (1.9 to 2.7 s) could flake on a loaded host |
| fab78416+c9a37a43 E54 | manager e2e vram_blocks_stay_keyed_by_the_workers_start_across_a_relink_and_a_pending_reload | captured prefix ignored; *wrong fix*: capture only the fingerprint; *wrong fix*: capture only the binary mtime | FAIL all three: "timed out waiting for the unmapped block's release after a relink" / "... with a restart pending" | PASS | SOLID |
| c9a37a43 E54 | manager e2e after_a_relink_a_park_of_a_worker_on_blocks_frees_the_card_and_the_claim_is_granted | captured prefix ignored; fingerprint only; mtime only | FAIL, FAIL ("the manager ignored UNMAPPED after the relink"); mtime only PASS (expected: a relink only) | PASS | SOLID together with the case above |
| 90b8649c | mempress_weights_test_card a_failed_flush_releases_nothing_reports_nothing_and_is_retried | not run | n/a | n/a | NOT CHECKED (card only). From reading: tests behaviour (unmap-hook calls, fdinfo VRAM, the owner's block contents), and SKIPs on a backend that cannot import |
| 435c310e | pool.rs pool_a_small_host_claim_takes_a_free_chunk_and_leaves_the_layer_copies | make_room: layer copies before free chunks | FAIL | PASS | SOLID, but see the survivor below |
| 435c310e | pool.rs pool_under_pressure_takes_free_chunks_first_then_the_layer_copies_still_needed_then_saved_kv | tick: layer copies before free chunks | FAIL | PASS | SOLID |
| 435c310e | pool.rs pool_does_not_grow_back_into_room_it_just_gave_up | grow-room ignored; regrow hold removed | FAIL both | PASS | SOLID (unit only: the e2e tests pass under both) |
| 435c310e | e2e a_host_claim_takes_a_free_chunk_first_and_else_the_layer_copies_that_fit_best | layer copies first; reclaim_layers largest-first | FAIL both | PASS | SOLID |
| 435c310e | e2e host_pressure_takes_free_chunks_first_then_layer_copies_then_saved_kv_of_stopped_models | tick: layer copies first | FAIL | PASS | SOLID |
| 435c310e | (survivor) all pool unit + e2e tests | *wrong fix*: make_room asks reclaim_layers for the whole shortfall, not the rest after the free chunks | PASS (9 unit, 2 e2e) | PASS | WEAK: "only what is short" in make_room is not tested where the free chunks cover part of the claim. New test on branch `mutation-review` (below) |
| f7011aca | mempress_weights_test_card shared_file_ranges_refused_the_memlock_limit_warn_once_and_still_reach_the_card (+ teardown measurements) | not run | n/a | n/a | NOT CHECKED (card only). From reading: counts a log line, which is fine because the defect was log volume, and it also checks that the data reaches the card. The teardown cases are measurements with wide thresholds; xw_teardown_child is a helper with CHECK(true) |
| 241c8f11 | mempress_agent_test vram_accounting_counts_the_managers_blocks_once_through_their_mapper | agent.cpp hunk reverted | FAIL: others_resident 27.9 GB vs 10 GiB, unaccounted -15 GiB, clients 49.4 GB > 32 GiB | PASS | SOLID for the arithmetic. Not covered: the wiring (engine_mem.cpp sets `owner_pid = getppid()`; VMem's `g_vmem_imported`). The test sets owner_pid and imported_bytes by hand |
| b3d7fcac | mempress_agent_test a_managed_worker_with_a_dead_manager_link_is_granted_only_what_is_already_its_own | dead link falls through to "a single engine: granted"; *wrong fix*: budget not latched (recomputed each claim) | FAIL both | PASS | SOLID |
| 077a99c3 | mempress_host_test kv_save_identity_names_every_option_that_changes_kv_contents_and_refuses_a_mismatch | weight_prefetch dropped from kv_numerics_key; draft_window dropped | prefetch: FAIL ("--weight-prefetch on and off give the same identity"); draft_window: PASS | PASS | WEAK: a hand-written list. draft_window, draft_ngram_max and calib_* are in the key but not in the test, so dropping one passes. The call from Engine::mem_kv_identity is not tested |
| 8a742583 | manager e2e admin_paths_are_refused_in_every_spelling_and_never_reach_a_worker | old is_admin; one decode pass only; case-sensitive; no `..` resolution; server.rs top-level check as before | FAIL all five: "/upstream/m1//admin/mem: 200 ... reached", `%2561dmin`, `Admin`, `x/../admin`; top-level: `//admin/mem` 404 not 403 | PASS | SOLID. Survivor: dropping the canonical `/v1/` check on the inference route passes. Those paths are refused earlier by is_admin, so this is defence in depth |
| bb1e812b | config_test every_option_the_parser_accepts_is_read_by_the_engine | `--mem-unpark-quiet-ms` re-added, unread; *wrong fix*: a new unread option whose field is `step` | FAIL ("Config::mem_unpark_quiet_ms is used by nothing but the parser"); `step`: PASS | PASS | WEAK: "read" means the field name appears as any identifier anywhere under core/, tools/, arch/ or plugin/. An unread option with a common field name passes |
| 00d476d6 | harness_test perf_a_loaded_host_scales_the_cpu_budget_and_a_real_slowdown_still_fails | load factor forced to 1; *wrong fix*: budget x4 whenever a budget is set (ignores load) | x1: FAIL (loaded.status 1 vs 0); x4: PASS | PASS (x3.04 under 20 spinners) | WEAK: cannot tell a load-following budget from a constant x4. It SKIPs on hosts whose CPU time does not grow under load, and the 1.5 ms probe reference is tuned to this i9 |
| 70acb3f0 | sched_test a_prompt_shorter_than_the_interval_takes_a_turn_snapshot_at_its_tail, a_short_prompts_prefill_writes_its_turn_snapshot | turn_snapshot() returns -1 | FAIL (ends != {1408, 1500}); the second case segfaults (reads checkpoint_tok[0] after a CHECK, not a REQUIRE) | PASS | SOLID (the segfault is test hygiene) |
| 70acb3f0 | mem_test a_conversation_keeps_its_newest_turn_snapshots_in_a_ring | ring never turns; *wrong fix*: ring keeps the oldest | FAIL both (size <= 3; kept set != last three tails) | PASS | SOLID |
| 70acb3f0 | engine_e2e_test a_short_conversations_follow_up_resumes_from_the_turn_snapshot | turn_snapshot() returns -1; ring off | FAIL: "reused 0 tokens"; ring off: PASS (one turn only, as expected) | PASS: "reused 576 tokens" | SOLID within its scope. See the Swift note below |
| 9305a490 | manager e2e test_ports_never_overlap_the_production_managers | old port formula (12000 + pid%500*32, wrapping over 20000) | FAIL: 49536 ports, e.g. 18607, 18608 | PASS | SOLID for e2e.rs. The production range 18600..18856 is hard-coded, not read from radiance.conf. router_ported.rs has its own port_block (22000 to 30999), which this test does not cover; its comment "apart from e2e.rs's range" is wrong, since the ranges overlap |
| 9305a490 | manager_contract_test a_refused_bind_says_why_and_whether_something_listens_there | http.cpp hunk reverted | FAIL: no strerror(EADDRINUSE), no "nothing accepts connections there" | PASS | SOLID (a log-string test, but the log line is the feature) |
| fc31abbf | avx_check_general (part 3) | avx_check.cpp reverted; *wrong fix*: exempt any op libavx lacks; *wrong fix*: STALE not counted | FAIL: "libavx fails its own coverage"; "exit 0 although libavx lacks softmax"; "exit 0 although the exempt ops are all served" | PASS | SOLID |
| a65bf6fa E45 | arbiter.rs contract_the_orders_are_the_files_and_the_replies_are_read | `deadline_ms` renamed in park_order | FAIL | PASS | SOLID |
| a65bf6fa E45 | manager_contract_test contract_a_park_order_is_carried_out_and_answered_as_the_manager_reads_it | `vram_freed` renamed in the engine's park reply | FAIL | PASS | SOLID |
| 7ffbbd5d | e2e manager_metrics_move_with_their_events | park_freed counter not incremented | FAIL | PASS | SOLID (one mutation tried) |
| 7ffbbd5d | mempress_agent_test each_memory_metric_moves_when_its_event_happens | a refused claim not counted | FAIL | PASS | SOLID (one mutation tried) |
| 15beb3c6 | e2e s7_a_claimer_killed_mid_arbitration_leaves_no_claim_no_yield_and_no_grant_behind | claimer-gone check removed; `i.yielding = None` at exit removed; grants of an exited worker kept | claimer check: FAIL; yielding: PASS; grants: PASS | PASS | WEAK: two of the commit's three manager changes are untested. "No grant behind" asserts nothing here: the claimer dies before any grant exists, so `committing == 0` holds either way. The exit-time yield clear is for a victim that dies while yielding, which no test does |
| 0db383cc C36 | mempress_fsm_test the_invariant_checks_catch_a_park_under_a_running_request | probe: printed the violations it raises | 1 violation, "I3: parks less restores is not what is parked" | PASS | WEAK: details under Defects (5) |
| 0db383cc | mempress_fsm_test random_* (text, generator) | not mutated | n/a | PASS (1988 checks, 30 s) | NOT CHECKED by mutation |
| e001b840, 37972998 | removals: config_test each_removed_lease_flag_is_refused_*, each_board_and_arbiter_option_is_refused_*; server/agent tests | not mutated | n/a | PASS (whole binaries) | NOT CHECKED: removals with name-by-name refusal guards |
| 29a07653 MCP | e2e mcp_transport_auth_catalog_and_direct_call_errors, mcp_upload_generation_edit_and_presets_use_normal_worker_dispatch; mcp/src/lib.rs unit tests | auth check off; Origin check off; request_id mismatch check off; request_id ignored; unknown-argument check off; steps check off; image reference check weakened to "is a string"; model check off; admission try_acquire -> blocking acquire | FAIL each (auth: both e2e; Origin: transport e2e; request_id: direct_generate_* and concurrent_retry_*; schema: schemas_and_validation_share_served_names; model: transport e2e; admission: concurrent_retry_*) | PASS | SOLID for these. Survivors: seed upper bound (2^53-1) removed: PASS; MCP-Protocol-Version check removed: PASS |

## Wrong fixes the tests missed

1. **Pool, make_room:** asking the reclaimer for the whole shortfall rather than what the free
   chunks left short passes all pool tests. On branch `mutation-review` (79ecd5df), new test
   `pool_a_host_claim_free_chunks_partly_cover_asks_the_layer_copies_for_the_rest_only`: passes
   on main, fails on that mutation ("layer copies asked for more than the free chunks left short":
   asked `[212992]`, i.e. the whole 3.25-chunk shortfall, vs `[16384]`).
2. **CPU budget:** a constant x4 budget multiplier, ignoring load, passes
   perf_a_loaded_host_scales_*. To reject it, the test would need a case like "3x the work fails
   unloaded". Not added: it is a timing-sensitive test on a host with E-cores, so a new threshold
   is not obviously right.
3. **Option coverage:** an unread option whose Config field shares a name with any identifier in
   the tree (`step`) passes.
4. **KV identity:** dropping `draft_window` (also `draft_ngram_max`, `calib_*`) from
   kv_numerics_key passes. Those options are not in the test's list.
5. **S7:** removing the exit-time `yielding = None` or the exit-time grant purge passes.
6. **MCP:** the seed range and the MCP-Protocol-Version check are untested.

## Defects and gaps found

No fix was found that does not fix what its test claims. The gaps:

1. **C32 wiring.** The engine's own SaveScope (engine.cpp:2263, `2 x mem-kv-save-budget-ms + 5 s`)
   is covered by no test. stop_signal_test builds its own child around the stop-signal unit, so
   removing the SaveScope from Engine::serve, or getting its bound wrong, passes. With no budget
   (`b == 0`) there is no watchdog at all, and repeated SIGTERMs are ignored, so the manager's
   SIGKILL is the only bound.
2. **241c8f11 wiring.** The accounting test sets `owner_pid` and `imported_bytes` by hand.
   Nothing tests that a managed worker gets `owner_pid = getppid()`, or that VMem import and
   decommit keep `g_vmem_imported` right (that needs the card).
3. **077a99c3 wiring.** Nothing checks that Engine::mem_kv_identity uses kv_numerics_key. The
   test calls the function directly.
4. **70acb3f0 and live Swift.** No test could have caught the problem. engine_e2e runs with
   `--num-speculative-tokens 0`, and the sched_test turn cases leave `drafter.window` at 0.
   Separate sched tests cover the drafter hit cap (`prompt - draft_refill_`,
   scheduler.cpp:1543). No test combines it with a turn snapshot. A turn snapshot sits one block
   short of the previous prompt's end, so it is out of reach whenever a follow-up adds fewer new
   tokens than the drafter window (2048 for Swift). A sched_test case with `drafter.window = 2048`
   and a 300-token follow-up would have shown it.
5. **C36 self-check overclaims.** "The invariant checks catch a park under a running request"
   raises only "I3: parks less restores is not what is parked". That is the harness's own
   counter, which disagrees because the injected call skips the harness's bookkeeping. Neither the
   I1 detector nor the I2 "runnable" check fires (1 violation in total), although the comment says
   the agent "still says runnable". Also, on a text engine I1 is enforced by the harness's own
   copy of Engine::mem_weights_park (`World::park` refuses while `in_flight > 0`), and the same
   harness checks the result. So for text engines I1 tests the test's code, and a regression in
   core/engine_mem.cpp's glue cannot fail this binary.
6. **Test hooks in production binaries** (noted, not defects): `RADIANCE_MANAGER_FAKE_HSA` in
   the manager (any value switches HSA to fake handles); `rad_aql_test_fail_flush_alloc` in the
   engine.
7. **MCP media and uploads** are served before the API-key check (`GET /mcp/media/<ref>`,
   `PUT /mcp/uploads/<token>`). They are capability URLs with 256-bit random ids, and e2e asserts
   that an unauthenticated download works, so this is by design. Recorded here so it is a
   decision, not an accident.
8. sched_test a_short_prompts_prefill_writes_its_turn_snapshot reads `checkpoint_tok[0]` after a
   CHECK, not a REQUIRE, and segfaults when the turn snapshot is missing. It still fails, but as a
   crash.

## Not run

- The card tests (90b8649c, f7011aca): read only.
- Scenario S9, the FSM random runs, and the Stage 4b and board removals: not mutated.
- harness_test's perf case ran 3 times, with 20 spinners at nice 19 for about 10 s each run.
