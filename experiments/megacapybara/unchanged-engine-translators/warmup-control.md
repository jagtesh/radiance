# Explicit target-only control warmup adaptation

The planned same-Tiny greedy control retains native context4096, target/KV
formats, PTX payloads, exact request and checkpoint identities. It may pass
`--warmup-context1024` to shorten only the first two synthetic warmup prompts.
This is an explicit change to warmup execution, not observation-only or
unchanged native execution. It is not enabled in the forestv21 trial or the
user launchers.

The original symbol is `warm_up(Engine&, Tokenizer const&, bool, int,
Settings const&)` at0xb03d0. Its integer argument controls concurrent warmup
threads, not context. The routine reads Settings+0x118 into a local stack slot
at0xb042e/0xb0435. At0xb08d9 it reads the local value into EAX; the following
instructions at0xb08dd derive the first two request lengths as context−400
and context−200, capped at4600/4800. Remaining two prompts have300tokens.

The adapter checks the pinned instructions at0xb08dd and requires EAX4096,
then changes EAX once to1024, producing624/824-token synthetic requests.
It compares Engine's first0x40c9bytes and Settings' first0x120bytes before/after
the register change and records matching hashes and the unchanged4096setting.
It does not write either object, the model, native instructions or the original
checkpoint. This memory snapshot covers the local mutation, rather than
claiming that warmup leaves caches unchanged.

The original warmup calls `Engine::forget` at0xb0cc0. A selected hardware
breakpoint at its normal return site0xb0cc5 verifies that call's original
bytes and the unchanged Settings context. It records normal completion and
hands the fourth hardware breakpoint slot to the accepted-token observer,
before the API opens. The three existing hardware slots retain runtime801,
prefill progress and round observation. Any guard or handoff error fails closed.

[Native decompilation, exact assembly/instruction guards and adapter source](../results/20261031-unchanged-engine-warmup-contract-v1/).
[CPU override/normal-forget-return/observer handoff gate](../results/20261031-unchanged-engine-warmup-handoff-cpu-v2/receipt.json).
The subsequent [live control](../results/20261031-unchanged-engine-target-greedy-v22/target-control-milestone.json)
now separately records successful guards, unchanged Engine/Settings snapshots,
normal native forget completion and context/KV capacity4096. HELLO, JSON and
the2045-token capped greedy fixture complete with full accepted-token capture. No timings from these observed
runs are used for performance comparison.
