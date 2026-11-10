# Uncapped output and recurring reasoning guidance — 2026-11-10

The authorized router/backend restart activated the matched ABI37 runtime. [Deployment receipt](deployment.json) verifies the live executable SHA256 against the frozen manifest. [Live server settings](server-info.json) show no default output allowance or thinking-token budget, and enabled guidance at8000 reasoning tokens then every1000 additional reasoning tokens. The policy is staged in all20 downloaded-DFlash profiles, including generated modes, and both standalone Swift launch paths.

| Setting | Deployed value | Control |
|---|---|---|
| Default output allowance | `auto`, remaining context | `--default-max-tokens` |
| Deployment maximum output cap |0, disabled | `--max-tokens-cap` |
| Default reasoning budget | unset, disabled | omit `--thinking-token-budget` |
| Guidance | on | `--thinking-wrapup` / `thinking_wrapup` |
| First reminder |8000 reasoning tokens | `--thinking-wrapup-start` / `thinking_wrapup_start` |
| Reiteration | every1000 additional reasoning tokens | `--thinking-wrapup-interval` / `thinking_wrapup_interval` |

Reminders include their own tokens in the reasoning counter, run through normal target sampling/KV/usage, and respect grammar and token suppression. A configured interval shorter than the reminder is extended to its length to avoid overlapping messages. Reminders never close reasoning or terminate generation. Their effect on the model's decision to answer is not guaranteed. Client-specified finite output/thinking budgets remain authoritative, as do natural EOS, context capacity and cancellation. An unbounded request reserves its remaining context in admission; concurrent unbounded requests can receive capacity429s. Bounded parallel requests remain functional.

The injected guidance is:

> I need to wrap up now. Finish the essential reasoning, then give the final answer or tool call. Anything unresolved can be handled in the next iteration; briefly note it in the final response.

## Live checks

| Test | Output tokens | Reasoning tokens | Finish | Reminder count |
|---|---:|---:|---|---:|
| [restart-warmup](restart-warmup.json) | 2 | 0 | stop | 0 |
| [recurring-reminder](recurring-reminder.json) | 1024 | 1024 | length | 11 |
| [uncapped-over-2048](uncapped-over-2048.json) | 3631 | 0 | stop | 0 |
| [parallel-0](parallel-0.json) | 106 | 0 | stop | 0 |
| [parallel-1](parallel-1.json) | 106 | 0 | stop | 0 |

The intentionally small32/96 reminder stress test uses an explicit client1024-token allowance. It reaches that allowance with reasoning open, demonstrating that guidance does not force an answer. This is a behavior/safety check, not a quality claim. The uncapped3631-token request naturally completes beyond the previous2048-token deployment default. Parallel tests are two concurrent real router requests with explicit160-token allowances; both naturally complete.

Full host suites: configuration2962checks/74cases; sampler9718/131; server536354/196. Logs are in this directory. They cover periodic guidance, no forced close, speculative prefixes, natural close, explicit budget priority, request overrides and invalid settings. GPU live checks use production DF16; no decode-speed conclusion is drawn from these functional tests.

## Operator changes

Edit the profile's `command` options, then perform an authorized model reload/restart to apply startup settings. Request fields take effect immediately without restart. `scripts/configure-unbounded-output.py --runtime build/releases/unbounded-reasoning-abi37-20261110 --start 8000 --interval 1000` stages all profiles for that runtime. See the [audited engine limits](../../docs/ENGINE_LIMITS_AUDIT.md), [pipeline limits](../../docs/PIPELINE_LIMITS_AUDIT.md), and [searchable source inventory](../limits-audit-20261110/README.md).

## User requirements preserved

> By the way, I did not say that the boundary needs to be 2048. So just know that it is a configurable number. Also, the grace is a configurable number. Make the boundary for insertion of the guideline as 8000 tokens (configurable) and after that, at every 1000 additinal tokens, just reiterate. No hard limits.

> Hurry up a bit and please restart when implemented, keep the other work going on in a parallel thread (as a subagent to do it not yourself)

The optional default-cadence uncapped`xhigh` natural-stop run was cancelled by the test operator after it remained active beyond the quick functional-check window; its natural-stop/quality outcome is **not established**. This cancelled only our client request and released serving capacity; no engine limit was added. See [receipt](uncapped-reasoning.json).
