# FP8 head scale-LDS route proof

PASS: baseline SCALE_LDS=false 4/4 target calls; candidate SCALE_LDS=true 4/4 target calls. Both native completion captures valid with zero drops. Fourth lm_wmma_kernel template parameter is SCALE_LDS (source line624). Full demangled symbols, steps and trace hashes are in [route-proof.json](route-proof.json).

Diagnostic signal overhead applies. This proves the optimized route executed; it establishes no serving throughput, physical GPU idle or aligned-head integration result.
