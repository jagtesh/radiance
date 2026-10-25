# Native research on the older engine

The five ordered native candidates in commit 0d26ab5 did not improve serving
throughput. Their runners, C++ fixtures and results are preserved here. The exact
research runtime/architecture/kernel delta is retained in `legacy-native-1.3.patch`.
`legacy-core-1.3.patch` also preserves the earlier native optimization delta,
including superseded proposal transport and unpromoted sampler/scheduler paths.

The 1.12 rebase keeps upstream's new chained-kernel launch paths, row strides,
prefetch/anchor policy and tuning tables. Old runtime hooks for selected-row
norm/gather, BF16 fixed-shape projections, recurrent-store policy, MXFP4 LDS
lookup and FP8-head layout/scale experiments are not active in this engine.
Their extra native fixture targets are not added to the default build.
Historical scripts that set their RADIANCE_EXP variables are not supported
ablations of 1.12 and must not produce performance claims for it. Port a
candidate only with a new hypothesis and matching correctness/ABI validation.

The production draft-cache and sampler/MXFP4 fusions are reviewed separately;
see docs/RADIANCE-REBASE.md for their status and validation boundaries.
