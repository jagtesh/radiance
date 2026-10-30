# MegaCapybara v1.38 recovered inspection data

These files are derived from the official Linux engine with SHA-256
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`.
Upstream MIT license/copyright is preserved in `LICENSE.MegaCapybara.txt`.
This is **not** recovered portable engine source or a supported AMD library.

Follow-up on 2026-10-30: the two isolated Qwen38 selector entries have now been
translated and tested on R9700, including direct-HIP loading of their AMD code
objects and C++ argument-carrier execution. See the
[PTX-port experiment](../ptx-port/README.md). The extraction-time limitations
below still apply to the other kernels and to the unavailable full-engine ABI.

## Useful artifacts

- `host-symbols.json` / `mc138_symbols.hpp`: 4,729 text/code symbols, exact mangled names, demangled parameter signatures, offsets and lengths. The ordinary C++ return types and class layouts are not encoded in these names. The executable's dynamic symbol table does not export these routines; catalogue entries are not `dlsym`-callable APIs.
- `ptx-000.ptx` through `ptx-014.ptx`: 15 recovered CUDA ELF `.nv_debug_ptx_txt` sections, with their NUL-separated lines joined. They contain 96 kernel entry parameter lists. These are **debug PTX**, not a verified loadable CUDA module; reassembly and GPU execution are untested. No `.debug_info` type section was found in the inspected first CUDA image.
- `mc138_kernel_args.hpp`: 60 generated argument-carrier structs for relevant kernels. `addresses()` returns the per-argument addresses expected by a CUDA-style launch API; no contiguous packed-argument ABI is assumed. Friendly aliases include `Qwen38SelectorWalkArgs` (12 arguments), `Qwen38SelectorPairsArgs` (8), plus Qwen35/FlashNext variants. Pointer qualifiers in the original PTX are retained in `manifest.json`; values are carried as 64-bit bits, never assumed to be valid AMD device addresses.
- `mc138_observed_layouts.hpp`: a deliberately partial 24-byte Qwen38 selector walk-parameter view, supported by the PTX's stride and field loads. Its opaque four bytes are not assumed to be padding. Field semantics are not an authoritative recovered author API.
- `mc138_cpu_leaves.hpp`: exact bytes for three audited, relocation-free Linux x86-64 CPU integer routines. They make no calls or memory references and need no engine objects or CUDA initialization. The adapter interprets RAX as 64-bit result bits on bounded nonnegative inputs; it does not claim to recover original signedness.
- `manifest.json`: hashes, module provenance, kernel parameters, generated type mappings, inspected CPU leaves and limitations.

## Tested direct CPU calls

The independent adapter copies only the three whitelisted instruction sequences into an anonymous writable page, changes it to read/execute (never RWX), then calls those copied **unchanged routine bodies** through the observed SysV register ABI. It does not load the original engine executable, run its constructors, call methods with guessed `this` layouts, or initialize CUDA. This is not a general executable loader.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -Iexperiments/megacapybara/recovered-v1.38 \
  experiments/megacapybara/mc_cpu_leaf_probe.cpp \
  -o build/megacapybara-release/mc_cpu_leaf_probe
flock -n /tmp/radiance-gpu-experiments.lock \
  build/megacapybara-release/mc_cpu_leaf_probe
```

All 162 checks pass. On the tested nonnegative domain, the original bodies return:

| Routine | Observed result in floats |
| --- | --- |
| `kernels::mtp::sample_scratch_floats(rows, n)` | `rows * (n + 32 * ceil(n / 2048))` |
| `flash::attn_scratch_floats(a, b)` | `8256 * a * b` |
| `flash::dn_prompt_scratch_floats(n)` | `405696 * ceil(n / 16)` |

These are scratch-size observations, **not** inference throughput measurements or proof of a memory layout for other buffers. Inputs outside the bounded nonnegative test domain are not supported by the adapter.

## Findings worth investigating next

Exact host parameter signatures exist for `Engine::round_forest`, `Engine::forest_wide_cost`, `Decoder::verify_forest`, `Decoder::commit_forest`, `Decoder::verify_tree_gpu`, and the Qwen35/FlashNext counterparts. They are useful starting points for targeted disassembly, but their presence alone does not establish an algorithm.

The Qwen38 selector walk's recovered body has 1,048 lines, shared 16-score storage, seven-position/16-candidate indexing, floating-point division and exponentiation, and keyed integer mixing. In the observed walk parameters, offset 0 feeds a score divisor; offset 4 participates in a probability-threshold branch; offset 8 feeds round-indexed integer mixing; offset 16 selects a candidate-copy bypass. These describe observed operations. Whether the threshold is configured as nucleus sampling, and its actual production values, still require host-side tracing. Do not equate this evidence with complete acceptance-rule or forest parity.

Next useful work is recovering the selector's complete conditional law and the host-side forest parent/commit contract, then validating independent CPU/HIP equivalents. Calling the full engine directly would additionally require its unavailable object layouts, runtime state and CUDA services. The headers do not solve those dependencies.

## Reproduction

Run `extract_binary.py ENGINE --out NEW_DIRECTORY` against the official engine with its `LICENSE.txt` alongside it. The extractor checks the full engine hash before reading ELF images and whitelists exact CPU instruction bytes. It invokes only static inspection utilities, never the engine. `mc138_observed_layouts.hpp` and this interpretation document are separately reviewed notes, not auto-generated declarations.
