# Native MegaCapybara launcher

`run_native.py` restores the pinned compatibility library and all five PTX
payloads from the durable experiment snapshots, verifies the original engine and settings,
genuine Tiny/drafter checkpoints and ZLUDA runtime, then runs a foreground
localhost server. It holds `/tmp/radiance-gpu-experiments.lock` for the entire
GPU lifetime and stops only its own process group. Existing model files,
installed bundles and services are not changed.

The configuration selects the v20 linear DFlash profile: one conversation,
context1024, FP8 activations, BF16 KV, native draft length1, and the explicitly
validated launch/history/attention/arithmetic adapters. It preserves synchronous
correctness observation and tracing. This is a correctness profile; its timings
are not a performance result. The explicit `native-forest-config.json` profile selects the separately tested
branching route: context4096, draft budget15, draft length0, original
`DN_SPLIT=0`, exact auditv24 and all five v7 PTX payloads, including the
validated cap16 storage adaptation. It has matching argv/settings/payload
hashes to the livev21 trial; its HTTP HELLO/JSON and both capped long-prompt
checks passed. Exact same-Tiny greedy parity remains pending. This is a single-conversation
profile with native sampled-tree mode disabled. A sampled HTTP fixture
does not prove sampled-tree serving; runtime host `round_forest` calls do not
establish concurrency.

The launcher has passed CPU preparation with complete model/runtime/audit/PTX
checksum verification and rejects occupied GPU locks or localhost ports before spawning an
engine. Every API call additionally checks that its listening socket belongs
to the exact native child PID. Fifteen CPU regressions cover occupied/foreign
listeners and late runtime/hash failures; final success also requires a clean
post-shutdown error scan and unchanged original/isolated executable hashes. **The launcher's own live API smoke is still pending.** The underlying
v20 harness already passed HELLO/JSON with real speculative rounds; that alone
does not substitute for testing this new launcher path.

From `/opt/radiance`:

```sh
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --prepare-only
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --smoke-test-and-exit
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py
# Explicit branching profile (long original native warmups):
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --config experiments/megacapybara/unchanged-engine-translators/native-forest-config.json
```

After the launcher prints `Ready`, an ordinary local client can use the API:

```sh
curl --fail-with-body http://127.0.0.1:18948/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Reply with exactly HELLO and no other text."}],"max_tokens":16,"temperature":0,"seed":42,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

The default command stays in the foreground after the original native warmups
and prints its API URL. Ctrl-C stops that server and releases the GPU lock.
The explicit smoke option runs ordinary HTTP HELLO and JSON42 requests through
the same launch path, records responses and `/stats`, then exits. Each run has
its own logs, exact argv/environment, restored-artifact manifest and receipt in
`/tmp/radiance-native-megacapybara/runs/`.

The exact native ELF and506-byte default settings are also archived locally.
If the original ELF path is missing, preparation restores a verified copy into
the launcher state directory; an existing mismatched original or restored file
is rejected and preserved. Four CPU restore/error cases pass.

`native-linear-config.json` contains the paths, all relevant hashes and pinned
publisher URLs. `--download-missing` can recover absent runtime/checkpoint files;
it checks capacity first and verifies complete file sizes and SHA256 hashes.
It preserves failed/partial or mismatched existing files for inspection.
The current model paths and launcher state are in tmpfs: reboot removes them,
and downloading18GB consumes host RAM. A configuration copy can point the model
paths at persistent storage with sufficient space; hashes remain pinned. No
sparse metadata input is used by this launcher.

The current machine needs the installed ROCm libraries under
`/opt/rocm/core-10.0/lib` and GPU access to `/dev/kfd`. The small launcher config
controls the context, port, memory floor, startup deadline and log bound.
Changes outside the validated default profile require their own live checks.
Linear startup allows1800seconds; the context4096 forest profile allows5400seconds for the original warmups, host available
memory must remain above4GiB, and diagnostic logs are bounded to256MiB. Real
kernel failures or a first-bad tensor capture stop the server.

The unchanged native ELF does not imply an unchanged CUDA runtime. The precise
identity override, PTX transformations and selected adapters are documented in
[the linear milestone](dflash-milestone.md) and pinned runtime snapshots.
