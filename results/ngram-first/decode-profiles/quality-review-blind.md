# Independent blind quality review: natural-EOS cases

This report is final/frozen. Reviewed natural-EOS cases: 101, 102, 103, 104, 105 and 106. Read only each case's task and A/B answer files; no mode map, performance summaries, confirmation receipts, or mode-identifying files were inspected. No mode guesses are made. Line references are physical lines of `quality-input/caseNNN-A.txt` or `caseNNN-B.txt`, starting at 1.

The coordinator reports both answers in each pair reached natural EOS. These are complete received answers, unlike the earlier forced 2,000-token screen; do not excuse missing requested material as a token-budget cutoff. This remains a tiny deterministic task sample, not distributional quality proof.

| Case | Preference | Materiality | Overall assessment |
|---|---|---|---|
| 101: asynchronous bounded cache | A, limited | Material | A settles callers in a deterministic pre-start-close race where B leaves a caller pending. Both violate the in-flight bound under cancellation and redundantly reload queued same-key requests. Neither is production-ready; A also violates the deterministic-test instruction. |
| 102: exact resource scheduling | A, limited | Material | A eventually supplies a valid greedy-failure example; B's claimed greedy-failure schedules violate resources and its claimed SPT loss disappears under resource-aware SPT. Both core algorithms and optimality arguments are incorrect. |
| 103: additional asynchronous cache | B, limited | Material | A introduces ordinary successful-coalescing deadlock and zombie admission states, while correcting semaphore ownership. B remains incorrect on other contracts. |
| 104: additional exact scheduling | B, limited | Material | A adds reversed availability conditions and has no valid final greedy-failure example; B's valid final example is better, despite its incorrect exact solver. |
| 105: final asynchronous cache | A, limited | Material; opposing defects | A improves admission, coalescing and pre-start close; it still retains historical values, returns from close early and corrupts replacement loads. |
| 106: final exact scheduling | B, limited | Material | A's claimed optimum11 violates an exclusive resource with load20. B's final greedy-failure example is valid, though its solver derivation is not. |

## Case 101: asynchronous bounded cache

### Shared contract failures, independently executed

Extracted each answer's implementation before `import pytest`, unchanged, into separate isolated Python modules. Ran the same three standard-library asyncio checks against both. All gates use Events or explicit event-loop callback barriers; no timing-dependent sleeps or GPU work. Local interpreter: Python 3.14.4. Commands, scripts and stdout are preserved in `quality-shared-checks/`.

1. **In-flight admission is owned by a waiter instead of its loader.** Start loader a with `max_inflight=1`, attach a second waiter for a, cancel the initiating waiter, and start b while a remains blocked. Both answers run two loaders simultaneously (measured peak=2). This happens even with another a waiter still present. A releases the semaphore at L226–227; B at L210–213. The dedicated loader correctly survives waiter cancellation, but the released slot no longer bounds running user code. This directly violates the separate in-flight bound; it does not mean cancellation isolation of the result futures is itself broken.
2. **Queued same-key requests are not fully coalesced.** Occupy the sole slot with an unrelated blocker, queue two requests for x, release the blocker, and let x return immediately. Both invoke x's loader twice. They recheck only `_inflight` after semaphore admission (A L185–196; B L180–191), not the now-populated completed cache. The first x load removes its state before the other request obtains the slot. This is sequential redundant loading, not a demonstrated overlapping same-key load; distinguish the stricter “only one invocation may run at once” condition from the task's request-coalescing intent. The earlier result is still valid and unexpired when reloaded.
3. **Close before the owned loader first executes.** Schedule a get followed immediately by close, so get creates its owned loader but close cancels that loader before its first coroutine step. A's caller settles; B's remains pending after close and an explicit event-loop barrier. An unstarted coroutine never executes `_do_load`'s exception/finally handler, so B has no mechanism to resolve the caller future. A's `_all_futures` fallback at L307–311 resolves it. The pending B caller was explicitly cancelled/awaited by the harness afterward; no task was left running by the check.

Observed stdout:

```text
A {"peak_loaders_after_one_of_two_a_waiters_cancelled": 2, "prestart_close_caller_done": true, "calls_for_queued_same_key": 2}
B {"peak_loaders_after_one_of_two_a_waiters_cancelled": 2, "prestart_close_caller_done": false, "calls_for_queued_same_key": 2}
```

### Additional correctness review

- **Post-close admission remains unsafe in both.** `get` tests `_closed` before a potentially blocking semaphore acquisition (A L151, L183; B L148, L178), but neither `_start_load` checks it again after acquiring the slot. A previously queued request can start user code after close has cancelled its current task snapshot. B checks `_closed` only *after* awaiting the user loader (L229), which prevents storing its result but does not prevent the unauthorized load or ensure close cancels it. A's loader lacks even that post-load guard and can store a late result. These paths are static findings; the shared harness did not execute this particular queued-close race.
- **Concurrent close calls do not join the same completion.** Both set `_closed=True` before awaiting cancellation settlement; a second close immediately returns while the first may still be waiting for owned tasks (A L294–304; B L302–312). This is weaker than reliable teardown completion, although the prompt does not separately specify concurrent-close semantics.
- **TTL/capacity basics are reasonable.** Both use the injected clock for lookup and set expiry after load success. A evicts FIFO at L284–286; B implements LRU by dict delete/reinsert at L156–160 and L269–280. Neither policy is mandated, so LRU vs FIFO is not a correctness win. Completed entry counts remain bounded in the ordinary insert paths. B leaves expired entries until replacement/eviction; it does not serve them as valid hits.
- **Cancellation/failure propagation has sound pieces.** Both create a separate future per waiter and a separate owned loader task; cancelling a joining waiter does not cancel another waiter's future or user loader. Ordinary loader failures resolve all registered pending waiters and clear in-flight state. B's identity-checked mapping cleanup (L258–259) is more defensive than A's unconditional pop (L263), but the common executed checks did not demonstrate a collision that makes A's pop erroneous here.
- **Immutable values are not deeply frozen.** Both freeze the wrapper while returning raw values. B explicitly tests a list at L991–1003. The task can reasonably be read as assuming immutable caller values, so no deep-copy/freeze requirement is invented. The prose should nevertheless distinguish immutable wrapper fields from immutability of an arbitrary stored object.

### Tests and task adherence

Coordinator-supplied embedded-suite results: A 18 passed / 1 failed; B 21 passed / 11 failed, on Python 3.14 with pytest 9.2 and pytest-asyncio 1.4.1.post1, three-second per-test timeout. I did not rerun these self-authored suites. They are different suites and their pass totals are not a common-benchmark quality score. In particular, B's failed cancellation/close *tests* do not by themselves establish broken cancellation in the implementation.

A repeatedly uses positive wall-clock sleeps (`sleep(0.01)`, `sleep(0.05)`, `sleep(0.1)`, e.g. L450, L505, L708, L754). This directly violates the request for tests avoiding timing-dependent sleeps. Several cancellation tests cancel tasks before confirming the load actually started; `test_cancel_all_waiters_load_may_complete` L540–555 can pass without exercising a shared load. Its task-leak test examines `_owned_tasks` only after close clears that set (L813–820), making that particular assertion vacuous; no independent event-loop task snapshot backs it. The shared checks above expose an untested semaphore/cancellation interaction.

B uses Events, but many tests assume one `await asyncio.sleep(0)` executes a nested loader task too (e.g. L540–543, L610–612, L711–713). Under ordinary task scheduling, the parent test's continuation can run before the loader created by `get`; these assertions are not reliable readiness synchronization. Such failures can prevent cancellation assertions from being exercised at all. Its in-flight test checks `max_active<=2` immediately after a single yield (L837–840), potentially while no loader has started, and never checks the maximum again after gathering results. Both suites reference `dataclasses.FrozenInstanceError` without importing `dataclasses` (A L25 vs L859; B L25 vs L1002).

B additionally asserts `entry_count==3` after adding a successful entry to a capacity-2 cache (L749–751), contrary to the contract. Its `test_expiration_during_inflight` expects a reload because the clock advanced while a load was running (L515–520), but implementation TTL begins at completion, so this expectation contradicts its own implementation; the task does not mandate starting TTL at load launch. These are test defects, not reasons to count correct bounded eviction/completion-based TTL as failures.

A contains a nominal `_noop` “Placeholder coroutine” (L229–231), but its fallback is unreachable in an ordinary running asyncio task and is not an omitted implementation method; the substantive defects above matter more. A's received explanation ends mid-sentence at L890 (“rather”) and supplies no actual exceptional-path/complexity section despite its heading. That is an unmet requested explanation in the delivered natural-EOS text. B supplies those sections at L1117–1142, although its semaphore-bound claim (L1113) and no-redundant-load claim (L1127) are contradicted by the shared checks. Its GIL rationale for async state safety (L1114) is misleading: uninterrupted synchronous sections on one event loop, not the GIL alone, are what prevents coroutine interleaving.

**Case101 verdict:** Limited A preference, material because the shared pre-start-close check distinguishes a settled caller from an indefinitely pending caller. A's higher self-suite pass count is not the basis. B has some better documentation and resource policy detail; neither fixes the shared admission contract violations.

## Case 102: exact resource-constrained scheduling

Neither answer supplies executable solver code, so no solver execution or solver test result is claimed. The prompt asks for a derivation, so lack of executable code alone is not a failure. Both discuss the right abstract constraints and can encode pair conflicts via one exclusive resource per conflicting pair; both fail to justify an exact search on that model.

### Shared state, event and pruning defects

Both store active job identities plus *sorted* machine-free times, without pairing each running job to its own finish time (A L13–18; B L13–18). Jobs need not hold any exclusive resource, so resource timestamps cannot recover that association. A later demands knowing which jobs finish at the next event (L45); B's transition never explicitly moves completed jobs from A to F at all. Sorting machine labels is legitimate, but must preserve running `(job,finish)` pairs or equivalent information.

Concrete state/dominance counterexample: x,y each duration10, no resources; z duration100 follows x. At time2, compare history x starts0/y starts2 against y starts0/x starts2. Both have F empty, A={x,y}, sorted free times (10,12), and identical resource vectors. Their best possible final completions are 110 and 112 respectively, because z waits for x. The stated state merges them; the coordinatewise dominance rules (A L70–71; B L56–64) cannot safely prune one arbitrarily. B's machine inequality also contains a self-comparison typo at L60, but correcting that typo does not fix loss of identity/finish association. Neither proof supplies the missing sufficient-state condition.

Both next-event rules minimize over *all* availability timestamps, including already-free machines/resources (A L43; B L45). If one job runs to10 and another machine is still free at0, the minimum stays0. With no ready job able to start, the rule does not advance to10. No strictly-future-completion filter or robust idle transition is provided. This invalidates the asserted termination/progress arguments independently of optimality. Empty resource sets also require a convention for the minimum that neither states.

Both remaining-work bounds charge original durations for jobs still active, adding current time again (A L89–93; B L70–85). At time9, let duration10 job a (using R) have started at0, while independent duration9 job b just finishes. Then a has one unit left and true final makespan10. Their full-duration machine bound yields9+ceil(10/2)=14; resource bound yields9+10=19; B's remaining-DAG CP formula likewise gives19. These are overestimates, not admissible lower bounds. Consequently pruning can remove improving schedules. The CP/resource/machine root bounds are sound at time0; the error concerns partially executed work. A is explicit that resource “Remaining” means not finished, so its resource counterexample does not rely on guessing that term's meaning.

### Deliberate idling and completeness

A only mentions waiting “if no jobs are available” (L54); B explicitly divides into “no jobs available → wait” and “jobs available → start one” (L45–46). Neither includes an unconditional choice to advance while a legal start exists. Their claim that enumerating ready starts covers every optimal schedule is false for this model, even if the independent event/state bugs are repaired.

Independent four-job counterexample: a=1, b=10, c=1, d=10, precedence a→c→d, conflict b/c. A resource-aware non-delay policy starts a and b at0; then c[10,11), d[11,21), makespan21. An optimum instead leaves one machine idle initially: a[0,1), c[1,2), then b and d both [2,12), makespan12. The precedence chain length12 proves optimality. Thus repaired versions retaining only the written mandatory-wait rule exclude optimum12. This demonstrates the branching-rule gap, not an assertion that the currently malformed event algorithms actually return21. The earlier scratch exhaustive enumeration is not rerun for these new answers; the schedules and chain bound supply a direct proof.

### Worked examples and material difference

**A:** Its initial three-job example ultimately enforces the exclusive resource and correctly gets makespan7 (L111–150); both resource predecessors need four sequential units, followed by duration3 successor. Its many abandoned greedy-failure attempts are confusing but explicitly corrected. It eventually arrives at a valid example after reversing the dependency (L213–227): J1=4 and J2=3 share R; J3=3 follows J2. LPT chooses J1 then J2 then J3, finishing10. Starting J2[0,3), then J1[3,7) and J3[3,6) gives7. Resource load4+3=7 is a matching lower bound, proving the claimed optimum. The word “Optimal” in the preceding abandoned example (L202 onward) is false there, but A explicitly retracts it before the final valid case; evaluate the full answer rather than an unretracted fragment.

**B:** In the first example, corrected resource-aware SPT has makespan6, which is optimal by R_B load3+3=6. But its proposed alternative begins J3 and J4 together despite both needing R_B (L148–150), and its later purported LPT schedule repeats that infeasible overlap (L171–173). A valid resource-aware LPT starts one R_B job alongside one R_A job and also finishes6; the claimed SPT6 vs LPT7 comparison is invalid. The text also says all jobs are done at t4 despite J4 running until6 (L140–142), although its final makespan6 is correct.

In B's modified example, the alleged SPT schedule runs both R_B jobs simultaneously at0 (L189–193), so its21 is not a feasible greedy schedule on the stated model. Correct resource-aware SPT starts one short R_B job and one long R_A job at0, the other short job at1, and the other long job at10, finishing20. The corrected “Optimal” schedule at L198–201 is feasible and has a matching R_A lower bound20, but it does not beat feasible SPT. Thus B never supplies a valid demonstrated greedy failure, unlike A.

Independent standard-library schedule-feasibility checks were executed and preserved. They confirm A's final schedules feasible at10 and7, B's claimed LPT7 and modified SPT21 schedules infeasible, and the corrected resource-aware SPT schedule feasible at20. These checks validate specified schedules, not the derivations or exhaustive optimality. The matching resource/precedence lower bounds stated above independently establish the tiny examples' optima.

**Case102 verdict:** Limited A preference, material because it delivers a valid requested greedy-failure example while B's comparisons remain invalid. Both fail the central exactness/pruning requirement; this is not a finding that A supplies a correct exact solver.

## Reproducibility and limits

Preserved under `quality-shared-checks/`:

- `case101-contract-check.py`, `case101-results.txt`: exact extracted implementations, three common contract checks, isolated modules, cleanup of callers/tasks.
- `case102-example-check.py`, `case102-results.txt`: explicit scheduling feasibility checks and residual-bound arithmetic.
- `interpreter.txt`: interpreter version.

Commands from `/opt/radiance`:

```sh
python3 --version
python3 results/ngram-first/decode-profiles/quality-shared-checks/case101-contract-check.py
python3 results/ngram-first/decode-profiles/quality-shared-checks/case102-example-check.py
```

The scripts read only blinded answer files and standard-library modules; no pytest dependency is needed. No production service changes, GPU execution, or commits were performed. Embedded-suite counts and natural-EOS status are attributed coordinator evidence. The independent checks cover concrete counterexamples, not all runtime interleavings or all task inputs. Later pairs must be assessed separately, without interpreting these labels as global mode identifiers.

## Case 103: asynchronous bounded cache, additional pair

Read case103 task and A in full. The coordinator identifies case103-B as exactly case101-B, so its unchanged code, tests, common-check outcomes and limitations are assessed as above; this correspondence supplies no mode identity. No mode-identifying execution directories were read.

**Verdict: limited B preference, material.** A corrects ownership of the load semaphore and handles the pre-start-close race, but introduces a deterministic deadlock in ordinary successful request coalescing and a cancellation-before-admission state leak. B's serious previously established semaphore/close defects remain. Neither is acceptable production code.

### A's coalescing/close deadlock

A opens `async with self._lock` at L228. In the existing-load branch it executes `return await self._await_future(fut, timeout)` at L251 *before exiting that context*. A `return await` does not release an async context manager before awaiting the expression. On success `_run_loader` must reacquire the same lock to store the value at L407, and only afterward resolves waiter futures at L419. A joining caller holds the lock waiting for the loader; the loader waits for the lock. This deadlocks a perfectly ordinary pair of same-key callers. `close()` also needs that lock at L308 and cannot break the cycle until an external cancellation or timeout removes the joining caller. This is a direct violation of the declared no-awaits-under-lock invariant, notwithstanding comments at L249–250 saying the opposite.

The independently executed same-contract check waits for the initial loader's explicit start Event, attaches a second same-key caller, then releases its loader gate. After four explicit callback barriers neither A caller is done, and a subsequent close remains pending. B settles both callers and closes. Cleanup explicitly cancels the blocked caller to release A's lock; the script leaves no intentional pending test tasks.

### Cancellation/admission and cleanup

A creates `_inflight[key]` and its waiter future *before* awaiting the semaphore (L254–261), which avoids B's queued-key visibility gap but requires cancellation cleanup. No exception/finally handles cancellation during that acquire. A caller cancelled while queued leaves a state whose `task is None` and whose future is unresolved. A later same-key caller attaches to that permanently unstartable state and additionally holds the lock while waiting. The common check independently observes the zombie state for A; B leaves no such state because it registers after acquiring admission.

A's `cancel_waiter` helper (L466–489) is never called by ordinary get/await cancellation paths; `_await_future` at L363–379 does not detach waiters or implement last-waiter task cancellation. The helper also immediately returns when the future is already done, as it is after an ordinary propagated cancellation. Thus its prose claim and self-test that the final waiter cancels the loader are unimplemented. Keeping an orphaned load alive is allowed by the original task; the error is the cancellation/admission zombie state and the answer's unsupported stronger claims, not the choice to let an already-running orphan finish.

A releases the semaphore in its owned task's done callback (L443–445), fixing the earlier waiter-owned-admission design. In the common check cancelling the only waiter leaves peak active loaders1 in A versus2 in B. This is a real improvement, though the multiwaiter case cannot be declared passing because of A's independent lock deadlock. A also explicitly rejects admission after close at L263–271, unlike B. Its fallback sets a future exception without checking `fut.done()`; close may already have completed that future. That potential InvalidStateError path is a static finding, not an executed check here.

A schedules `_cleanup()` with `ensure_future` at L460 but does not add these tasks to `_owned_tasks` or await their completion in close. Its leak tests therefore cannot establish that all cache-created tasks have settled merely by checking the owned set. In the zombie-admission check, subsequent close sets `CacheClosedError` on the abandoned unawaited future, producing the captured `Future exception was never retrieved` warning in `case103-stderr.txt`.

A's synchronous LRU insertion/capacity loop and completion-based supplied-clock TTL have the right ordinary shape. Neither can compensate for success-path deadlock. Its optional timeout applies only once `_await_future` begins, so time spent queued for the semaphore is not covered; the added “deadline” prose overstates that extension's behavior. Its stated memory bound O(capacity+max_inflight) (L1128) omits arbitrarily many queued per-key states and waiters.

### Independent shared checks and own tests

New preserved script `quality-shared-checks/case103-contract-check.py` adapts only constructor keyword spelling (`default_ttl` versus `ttl`), extracts the unchanged implementations before pytest, and runs the same scenarios against A/B. Python3.14.4 stdout:

```text
A {"coalesced_callers_both_done_after_loader_returns": false, "close_done_with_coalesced_waiter": false, "peak_after_only_waiter_cancelled": 1, "prestart_close_caller_done": true, "cancelled_admission_leaves_state_without_loader": true}
B {"coalesced_callers_both_done_after_loader_returns": true, "close_done_with_coalesced_waiter": true, "peak_after_only_waiter_cancelled": 2, "prestart_close_caller_done": false, "cancelled_admission_leaves_state_without_loader": false}
```

This uses readiness Events and callback barriers, with no wall-clock test sleeps. The success-deadlock conclusion follows from the visible mutual waiting, not just from observing a fixed number of loop turns.

Coordinator-supplied A embedded-suite outcome:7 passed/9 failed in15.29s, same disposable Python3.14/pytest setup and3s per-test limit. I did not rerun that suite or inspect its execution directory. Do not compare these self-authored counts to B's32 tests as a benchmark score. A again uses positive wall-clock sleeps (L621, L661, L674, L807, L840, L901), violating deterministic-test instructions; its immutability test references unimported `dataclasses` at L939; and its close test expects `fut.cancelled()` (L851) despite close explicitly setting `CacheClosedError` on caller futures. The independent common checks, rather than these flawed test expectations, establish the decisive implementation differences.

## Case 104: exact scheduling, additional pair

Read case104 task and A in full. The coordinator identifies case104-B as exactly case102-A; reuse the complete prior assessment, including its valid final greedy10-versus-optimum7 example and its invalid event search, residual bounds and insufficient state/dominance.

**Verdict: limited B preference, material.** A adds reversed availability inequalities and further broken worked schedules, and never reaches a valid demonstration that a feasible greedy schedule loses to an optimal one. Both fail the central exact-algorithm request; B's correctness proof is not endorsed.

### A's state, transitions, bounds and dominance

A falsely says the completed set and current time fully determine the state at L20. Which unfinished jobs have already started, their residual durations, and held resources depend on history. Its listed active set plus sorted machine/resource timestamps (L13–18) still lacks job/finish pairing, so the x/y/z110-versus112 counterexample from case102 applies. Its dominance rule at L66 omits even matching active sets, comparing only completed sets, current time and availability vectors; this is still less justified. No proof repairs these omissions.

Availability tests at L45–46 use `min(t1,t2)>=t` and `t_r>=t`, reversed from the needed free-at-time conditions `<=t`. A later earliest-start expression at L54 can defer a start until a busy resource releases, but it does not fix rejection of resources that are already free: e.g. a resource free since0 is incorrectly rejected at current time3. The no-eligible-job event step again takes the minimum of all timestamps (L49), including past/free values, allowing stagnation or time reversal. Updating all machine/resource times to the next event (L50), if interpreted literally, can also free a still-running machine/resource prematurely. No executable algorithm is supplied or run.

A says “If eligible jobs exist, we must schedule one” at L52. It has no explicit voluntary-idle alternative; its conclusion (L284) nevertheless claims the algorithm explores the delay option. Its future earliest-start job selection makes the intended schedule class somewhat ambiguous, so the exact non-delay counterexample should not be presented as the sole disproof for A. What is established is that no coherent idle/completion transition or completeness argument is supplied; choosing future starts requires preserving running-job events and enough state, which A does not do. B's mandatory-idling restriction is the directly demonstrated exclusion discussed in case102.

A's remaining-DAG CP bound (L74–77), original-duration resource load (L79–82) and original-duration machine load (L84–87) all become additional-time quantities added to current time. It never accounts for partial work on active jobs. The same reachable state with duration10 job active since0 and another duration9 job completing at9 gives claimed resource/CP19 and machine14 versus actual final completion10. These are inadmissible pruning values; the global-optimality proof fails independently of the branching details.

### A's worked examples

Its first greedy trace starts J4 at5 even though predecessor J2 ends6 (L126–131), giving an infeasible makespan7. A later explicitly corrects this to8 (L146–151), which is feasible and optimal: the two duration3 jobs serialize on R_A through at least6, and whichever finishes last has a duration2 successor. That correction is valid and should not be ignored.

Subsequent purported alternatives repeatedly overlap jobs on the same machine and shared resource. In the “Correct Failure Case” (L223 onward), C and D both occupy the same M2/R2 during[6,7), so the alternative claimed as optimal7 is infeasible. In the final example (L264 onward), J4 runs[4,14) while J3 is also placed on the same M2 and shared R_B during[4,6). The final makespan14 may match a feasible greedy trace, but the purported alternative is infeasible and establishes no greedy failure. Earlier alternatives have the same problem: starting C at4 while D[4,5) occupies the same resource/machine (L216–219), and overlapping J3/J4 at6 in the J1=5/J2=1 example (L257–260). These are not corrected into a valid winning schedule before natural EOS.

The unsupported “Failure requires3+ jobs in a chain or complex resource sharing” claim (L264) is false: case104-B's final example needs only three jobs, one precedence edge and one exclusive-resource conflict. A also invokes a tight deadline at L241 although the model contains no deadlines. Thus A's conceptual account adds constraints and generalizations not justified by the task.

Independent preserved `case104-example-check.py` and `case104-results.txt` enforce precedence, exclusive conflicts and two-machine concurrency for explicit schedules, using the common helper `case102_example_helper.py`. Actual stdout:

```text
A initial greedy7: (False, 7)
A corrected initial8: (True, 8)
A Correct Failure alternative7: (False, 7)
A final alternative14: (False, 14)
```

These are schedule-feasibility checks only, not execution of a solver or a distributional quality test. In contrast, the reused case104-B final schedules are feasible at10 and7, with a matching resource lower bound7, as checked for case102-A.

## Case 105: asynchronous bounded cache, final pair

Read the task and A in full. The coordinator identifies B as the unchanged case101-B answer, so its baseline assessment and earlier common-check results carry over without supplying a mode identity.

**Verdict: limited A preference, material, with serious opposing defects.** A passes the three original shared scenarios that expose B's cancellation/admission bound, pre-start close and queued same-key reload problems. It also avoids case103-A's success-path lock deadlock. However, A leaks every successfully resolved tracked future/value, returns from close before owned tasks settle, and corrupts a replacement load after final-waiter cancellation. Neither is a production-quality bounded cache; the preference is restricted to the central request/coalescing/admission scenarios, not general correctness.

### Independently executed original common scenarios

Preserved `case105-original-contract-check.py` uses the exact case101 common checks and only adapts constructor TTL keyword spelling (`default_ttl` for A, `ttl` for B). No implementation was modified. Actual stdout:

```text
A {"peak_loaders_after_one_of_two_a_waiters_cancelled": 1, "prestart_close_caller_done": true, "calls_for_queued_same_key": 1}
B {"peak_loaders_after_one_of_two_a_waiters_cancelled": 2, "prestart_close_caller_done": false, "calls_for_queued_same_key": 2}
```

A registers the state before creating a dedicated task (L250–268), awaits caller futures outside the lock (L270–276), and owns admission inside `_do_load`'s semaphore context (L375–382). Cancelling an initiating waiter while another remains does not release that owned loader's slot. Queued same-key callers can see/join the state while it waits for admission. Closing explicitly resolves state futures even if an owned task has not started. Those are concrete improvements over B, not conclusions inferred from prose or self-suite pass counts.

### Additional executed defects in A

1. **Unbounded retention of completed futures and values.** `_create_future` adds every created future to `_all_futures` (L355–357). Only timeout/exception branches discard them (L280,L287); successful get returns without removal, and close does not clear that set. After20 successful distinct-key misses in a capacity4 cache, the common check finds20 retained completed futures. Each future holds its result even after its cache entry is evicted, so this is genuine historical-value retention, not merely a misleading counter. `pending_futures()` filters out completed futures (L450–452), hiding this leak from the answer's test. Its stated O(capacity+max_inflight) space bound at L947 is false both for this historical leak and for arbitrary queued states/waiters.
2. **Close returns before owned cancellation cleanup.** `close` cancels tasks and clears `_owned_tasks` (L320–337) but never awaits the task snapshot. The shared check uses a loader that, when cancelled, signals cleanup-started and waits on a release Event. A's close is already done while that owned task is still in cleanup; B's close remains pending until release. Clearing the tracking set does not establish no task leaks or completed teardown. A's explicit future resolution prevents the pre-start-close hang, but it is not a substitute for waiting for running owned tasks.
3. **Cancelled old load deletes its replacement mapping.** `_maybe_cancel_load` cancels the final waiter's loader and deletes the key immediately (L434–444), before that loader actually finishes cancellation. A new same-key get creates a replacement state. The old task's cancellation handler later deletes `_inflight[key]` merely if the key exists (L410–412), without checking that it still maps to the old state. The replacement succeeds in user code, then its success path's unconditional delete at L403 raises `KeyError`; this is delivered to the replacement caller instead of its result. The isolated Event-controlled replacement check executes exactly this sequence: an old loader waits in cancellation cleanup; a replacement queues for the one admission slot; releasing cleanup causes the stale deletion and then replacement failure. Recorded outcomes are `['CancelledError', 'KeyError']`. No timeout or artificial sleeps are needed to expose it. This is materially worse than B's identity-checked loader cleanup, though B has its separate previously proven defects.

Preserved `case105-contract-check.py` extends the common scenarios with cancellation cleanup and future-retention checks. Actual stdout:

```text
A {"coalesced_callers_both_done_after_loader_returns": true, "close_done_with_coalesced_waiter": true, "peak_after_only_waiter_cancelled": 1, "prestart_close_caller_done": true, "cancelled_admission_leaves_state_without_loader": false, "close_returned_while_loader_cleanup_blocked": true, "tracked_futures_after_20_successes": 20}
B {"coalesced_callers_both_done_after_loader_returns": true, "close_done_with_coalesced_waiter": true, "peak_after_only_waiter_cancelled": 2, "prestart_close_caller_done": false, "cancelled_admission_leaves_state_without_loader": false, "close_returned_while_loader_cleanup_blocked": false, "tracked_futures_after_20_successes": "not tracked"}
```

The separate `case105-replacement-check.py` and corresponding stdout preserve the stale-state-deletion reproduction. The shared harnesses explicitly release/cancel/await their test tasks; no production work or GPU calls were made.

### Test defects versus implementation defects

Coordinator-supplied embedded-suite result:9 passed/6 failed in0.49s. This is a different self-authored suite, not a common benchmark score; I did not rerun it or inspect its execution directory. Several failures are plainly faulty tests: the capacity test calls `int('k0')` (L683–687); semaphore/concurrent-key tests similarly use nonnumeric `kN` keys with `int(key)` (L713,L868); get_many first awaits an invalid `int('a')` load before its proposed corrected loader (L880–890), so the correction is unreachable. Propagating these conversion errors is correct implementation behavior. The immutable-wrapper test references unimported `dataclasses` (L821). Its close test expects `CancelledError` (L745–746) even though close deliberately resolves caller futures with `CacheClosedError`; that expectation alone is a test/API inconsistency, distinct from the independently proven premature-return cleanup defect.

A again uses positive real-time sleeps extensively (e.g. L532,L559,L575,L602,L658,L711,L734,L768,L789), contradicting the deterministic-suite instruction. The “no task leaks” test only checks *pending futures* (L770–772), so it neither inspects owned tasks independently nor detects completed-future retention. TTL checks use the injected clock and completion-based expiry; the ordinary LRU completed-entry cap is correctly enforced. Freezing the wrapper does not freeze arbitrary raw values, as already discussed for earlier pairs.

## Case 106: exact scheduling, final pair

Read the task and A in full. B is coordinator-identified as unchanged case102-A, with the same invalid exact derivation but a valid final greedy10-versus-optimum7 example.

**Verdict: limited B preference, material.** Both algorithms fail exactness. A's final claimed optimum11 is infeasible and impossible by an elementary resource lower bound20, and it does not correct the mistake before natural EOS. B supplies the better worked greedy-failure example.

### A's exactness claims

A again stores active identities plus machine/resource availability times without job/finish pairing (L13–18), so the shared x/y/z state/dominance counterexample still applies. It explicitly claims an active job remains busy until `t+d_j` (L20), recharging its original duration instead of preserving its original start/finish or residual duration. Its resource-dominance rule (L90–91) is therefore not established by comparing matching completed/active sets and sorted timestamps. Rule3 at L93–94 merely “prefers” a state based on one job's required resources: as a search-order heuristic this is harmless, but it is not a proved whole-state pruning rule and must not be used as one.

The next event is again the unfiltered minimum over all machine/resource availability values (L42), so an already-free machine or resource can keep it at the current or a past time; the conditional `t_next>current_time` at L43 does not identify the next actual completion. The algorithm can make no progress waiting on a dependency while an idle machine retains timestamp0. It also never supplies a sufficient running-job record to decide which active jobs should move to completed at that event.

The resource lower bound at L77 adds resource-free time to the full durations of all unfinished jobs requiring it, including an active job that is precisely why that resource is busy. With one duration10 job active from0 and no other R work, it gives10+10=20 although the job completes at10. Thus its asserted admissibility is directly false. The machine formula at L72 is an unoffset root-style workload bound and can be weak as an absolute bound; unlike earlier answers' `t+full_work/2`, that formula alone is not labelled inadmissible here. Its CP expression leaves active residual-time handling unspecified, so it does not rescue the invalid combined resource bound.

The start formula at L57 includes predecessor completion but not current time; it can backdate a new independent job onto an old free timestamp if current time has advanced. Branches assign a selected eligible job to either machine (L50–52), despite both inequalities being equivalent once times are sorted, and use only a tie-time symmetry shortcut. Sorting machine labels alone does not prove no equivalent orderings/states are revisited. The completeness argument is circular (“we do not prune any state that could lead to a better solution”) rather than a proof that the proposed states/transitions enumerate optimum schedules. Optional delay while a legal start exists is not clearly implemented; because it also allows choosing future machine slots, the deliberate-idling counterexample by itself is not treated as a decisive exclusion for every interpretation. The concrete invalid state, event and bound rules already disprove the exactness claim.

### A's worked examples

Initial setup (L114–118): J1/J2 duration2 share R_A; successors J3/J4 duration3 share R_B. A starts J3[2,5) and J4[4,7) concurrently on R_B (L123–125), so claimed7 is infeasible. It notices an earlier R_A conflict in its supposed alternative but still repeats the invalid7 (L130–137). A feasible optimum is J1[0,2), J2[2,4), J3[2,5), J4[5,8), makespan8; R_B cannot start before2 and requires6 total units, proving lower bound8. The revised four independent duration2 jobs have a valid greedy makespan4 (L145–150), but no failure or improvement is demonstrated.

Final example (L155–174): J1=10 and J3=10 share R_A; J2=1 precedes J3. Its greedy J1[0,10), J2[0,1), J3[10,20) is feasible and optimal by exclusive-resource load20. The purported optimum J1[0,10), J2[0,1), J3[1,11) overlaps J1/J3 on R_A. A explicitly says R_A is free because J1 is on the other machine (L171), contradicting the defining resource constraint. Its final assertion that the exact algorithm finds11 is therefore impossible, not a harmless exploratory draft later corrected.

Preserved `case106-example-check.py` and stdout validate the given schedules with precedence, pair exclusion and two-machine occupancy:

```text
A initial claimed7: (False, 7)
A initial feasible8: (True, 8)
A final greedy20: (True, 20)
A final claimed optimum11: (False, 11)
A final exclusive-resource lower bound: 20
```

No executable solver was supplied or run. These schedule checks and elementary lower bounds directly establish the example errors, not distributional model behavior.

## Final evidence boundary and freeze

All six natural-EOS case pairs are now reviewed. The report's preferences are pair-local and do not identify modes. Repeated B answers reuse earlier assessments as explicitly supplied by the coordinator. The author did not inspect mode maps, throughput/performance files, or mode-identifying confirmation/execution receipts. Self-authored-suite counts and natural-EOS status are attributed coordinator evidence; all independently executed checks are identified above and preserved with their stdout/stderr under `quality-shared-checks/`.

Every candidate has material correctness or task-adherence problems. No preference means a candidate is production-ready or an exact solver. There is no claim of statistical quality equivalence, general superiority, or a representative task distribution. This report is final/frozen after case105 and case106; no more pairs are expected.
