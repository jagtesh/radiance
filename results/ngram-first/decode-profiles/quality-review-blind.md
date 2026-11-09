# Independent blind quality review: natural-EOS cases

This report remains open for additional blinded cases. Current reviewed cases: 101 and 102. Read only each case's task and A/B answer files; no mode map, performance summaries, confirmation receipts, or mode-identifying files were inspected. No mode guesses are made. Line references are physical lines of `quality-input/caseNNN-A.txt` or `caseNNN-B.txt`, starting at 1.

The coordinator reports both answers in each pair reached natural EOS. These are complete received answers, unlike the earlier forced 2,000-token screen; do not excuse missing requested material as a token-budget cutoff. This remains a tiny deterministic task sample, not distributional quality proof.

| Case | Preference | Materiality | Overall assessment |
|---|---|---|---|
| 101: asynchronous bounded cache | A, limited | Material | A settles callers in a deterministic pre-start-close race where B leaves a caller pending. Both violate the in-flight bound under cancellation and redundantly reload queued same-key requests. Neither is production-ready; A also violates the deterministic-test instruction. |
| 102: exact resource scheduling | A, limited | Material | A eventually supplies a valid greedy-failure example; B's claimed greedy-failure schedules violate resources and its claimed SPT loss disappears under resource-aware SPT. Both core algorithms and optimality arguments are incorrect. |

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
