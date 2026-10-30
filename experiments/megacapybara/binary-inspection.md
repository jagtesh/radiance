# MegaCapybara Linux v1.38: static inspection

Downloaded the official release archive on 2026-10-30, without launching its programs.

- Release: https://github.com/perkel666/MegaCapybara/releases/tag/v1.38
- Asset: `MegaCapybara-1.38-linux-x64.tar.gz`, 35,991,465 bytes.
- SHA-256: `b3e7d39e947f2e86dd4ca218aa764a0c265cd209bc13aea889fa7b41051b86ae`, verified against the digest in GitHub's release API.
- Archive and extracted files are local build artifacts under `build/megacapybara-release/`; extracted root: `unpacked-v1.38/MegaCapybara`.

The package is **not Electron**. Its 28 files contain a shell launcher, native x86-64 ELF launcher/engine executables, presets, settings, documentation and licenses. No JavaScript app, ASAR, Chromium payload or portable C++ source tree is present. The launcher links X11/Cairo/Pango/libcurl; the engine's direct shared-library dependencies are glibc/libm/the ELF loader, with `libcuda.so.1` visible in its strings. The supplied launcher script can install desktop dependencies, so it was read, not executed.

The native engine is not stripped: `.symtab` remains, along with a roughly 36 MiB `.nv_fatbin` section and `.nvFatBinSegment`. Function symbols expose names such as `megacapybara::Decoder::verify_forest`, `selector_pairs_kernel`, `deltanet_verify`, `attn_verify_splits`, and DFlash-family kernels. Embedded GPU text includes PTX `.version 9.0`, `.target sm_120a` and NVIDIA `mma.sync` operations.

This is more inspectable than an opaque stripped executable: selected host routines can be disassembled and embedded GPU programs investigated. Symbols alone do not establish their algorithms or correctness; no source-level MegaCapybara parity is claimed. PTX is NVIDIA GPU code, not recovered portable source or an AMD backend. A loader or GPU-name edit would not translate these kernels to the R9700. The archive contains neither a visible ROCm backend nor ready-to-build engine source. No binary patch or compatibility layer was installed, and no downloaded program was run.

Inspection tools used: `tar`, `sha256sum`, `file`, `readelf -d/-SW`, `nm -C --defined-only`, and `strings`.

## Follow-up extraction and testing

The [versioned recovery directory](recovered-v1.38/README.md) contains 4,729 host code symbols, 15 reconstructed CUDA debug-PTX line sections with 96 entry parameter lists, 60 generated launch-argument carriers, a partial observed walk-parameter view, and three audited CPU-leaf byte sequences. Full source return types/object layouts are not recovered. The native PIE does not export its ordinary engine routines for `dlsym`.

The independent CPU adapter calls copies of the three original, unchanged relocation-free routine bodies without loading the engine or its CUDA constructors. All 162 checks pass. Generated headers compile with C++17 and warnings-as-errors; extractor/parser tests pass. At extraction time, CUDA kernel execution/debug-PTX reassembly were untested. Direct calls into the full engine remain untested. This is not an AMD engine port.

## Isolated AMD translation follow-up, 2026-10-30

Two unchanged recovered PTX entries, Qwen38 `selector_pairs` and `selector_walk`, now pass isolated R9700 correctness checks through ZLUDA v6. Their translated `gfx1201` AMD code objects additionally pass direct-HIP tests with no CUDA/ZLUDA library loaded, including an executable C++ example using the recovered argument carriers. [Code, contracts, timing caveats and reproduction](ptx-port/README.md). This establishes two callable kernels, not matrix-kernel support, complete-engine parity or a serving-throughput gain.

The subsequent [matched production-Radiance yardstick](results/20261030-radiance-selector-yardstick/README.md) measures the actual updated DFlash2 plugin: greedy selector about 12.15 us versus MC 15.48 us; sampled selector about 163.76 us versus MC 19.89 us (MC optional diagnostic off). The sampled implementations use different precision/RNG/state work, so this is not a drop-in speedup claim. Radiance has no standalone all-pairs lattice equivalent. The repeated, warmed comparisons supersede the first exploratory timing table.
