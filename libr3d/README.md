# libr3d

RDNA3 (gfx11) GPU kernels. Build and contribution commands below describe the current
source interface; historical tuning reports are consolidated in
[TASKS.md](../TASKS.md). Operation contracts are in
[OPS.md](../docs/OPS.md); plugin interfaces are in [PLUGIN.md](../docs/PLUGIN.md).

## Building

Out of tree, against an installed radiance, the way a third-party plugin is built:

```
cmake -S libr3d -B build -G Ninja \
      -DCMAKE_PREFIX_PATH="$RADIANCE_PREFIX" \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
      -DRAD_GPU_TARGETS="gfx1100;gfx11-generic"
cmake --build build
```

`rad_plugin_gpu_targets(R3D_GPU_TARGETS "^gfx11")` filters the requested targets to the family,
and the project returns without a target when the filter is empty, so a build for gfx12 machines
never produces this library. `gfx11-generic` is the object for a gfx11 card the build did not
name, which is how one `.so` serves the family. In tree, `add_subdirectory(libr3d)` sits beside
libr4d's under the same `RAD_HIP_FOUND` guard.

`R3D_UNITS` lists the units as `"file|extra flags"`, each named after the entry point it provides;
the shared headers (`r3d_common.h`, `r3d_codecs.h`, `r3d_args.h`, `r3d_launch.h`, `r3d_tiling.h`,
`r3d_fp8_dequant.h`, `r3d_fwht.h`) provide no kernel. Every unit is compiled `-ffp-contract=off`,
which `rad_hipify` puts on all HIP sources; it is a correctness flag (see [Numerics](#numerics)).
`r3d_selftest.cpp` is a host-only CMake target that dlopens the built `.so`; it needs no HIP
toolchain to compile, so a build machine runs its static phases without a card.

## Adding a kernel

1. A unit named after its entry point, `r3d_<op>[_<geometry>].hip`, in `R3D_UNITS`.
2. The launcher in [`r3d.h`](r3d.h) and the shim in the unit, both under `extern "C"`.
3. The row in `r3d_rows.cpp`: the geometry, the dtypes, the constraints, and the tune axes only
   if the kernel has them. A geometry the kernel cannot serve is a constraint, not a check.
4. The selftest fixture for the row (the `Case` builder in `r3d_selftest.cpp`), with a geometry
   to the selftest's list.
5. The row runs with no new test code: the selftest walks the table, so a new row runs with no new
   test code; its geometry comes from the row's own `opd_shape`.
6. Measure it: `r3d_selftest <home>/kernels/libr3d.so --case <row>`, then
   `rad-kbench --home "$RADIANCE_HOME" --kernels libref:libr3d --op <op>`.

The constraints are the row's declaration of what it serves, read by the engine as a single source
of truth (the selftest checks every key against the op's declared parameters). Three rules: a
constraint on a key the band does not carry narrows the row to the graphs that state it (bind an
optional parameter and the row matches nothing for the graphs that omit it); a band's `dtype` is
the activation's, so a row whose dtype is a weight property (`logits_gemm`) constrains no dtype;
and a row's floor is its sibling's declared ceiling + 1 (the tiled rows open at `M >= 17` because
the m16 row declares `C_LE("M", 16)`). Hardware limits the kernel cannot violate (`n_vocab >= 4`,
`n_cand <= 1024`, `K % 32`/`K % 128`) go in the constraints too, checked at launch.

## Testing

[`r3d_selftest.cpp`](r3d_selftest.cpp) dlopens the `.so`, so an undefined symbol is its failure
rather than a link failure, and runs five gates:

* **Codecs** against the ABI's host versions in `rad_plugin.h`: bf16 and f16 over all 65536
  patterns in both directions; e4m3 over all 256 codes plus the encoder's saturating, subnormal,
  signed-zero and NaN cases; int8 against `rad_round_even_sat` over every tie; the widenings over
  the range in which they are exact; the bf16 pair packer against `rad_f32_to_bf16`. kbench compares
  whole ops, where a codec disagreement shows up only as a diffuse percentage, so the codecs are
  tested here.
* **The table:** unique names, a launch on every row, an `init` with a `fini`, the device domain,
  prose on every row, a schema for every `op`, every constraint key a declared parameter, each
  tunable's default among its ascending values, and the layout pair rule.
* **Band reachability:** every constraint a row puts on an optional parameter is listed. It is not
  an error (it is how a row says it serves only the form that states the parameter), but it must be
  a deliberate choice.
* **The schemas against `libref.so`** beside the plugin, with the loader's own comparison
  (parameter count, keys, types, requiredness; operand count, roles, optionality). One mistyped
  role makes the loader refuse the whole library.
* **Every row, run** on a card: buffers from the row's own `opd_shape`, filled per its fill code,
  outputs checked whole, one child process per row so a GPU page fault names its row and the run
  continues. Without a card the static phases still run, so a build machine runs them.

The numerical authority is `rad-kbench`, replaying a recorded fixture against libref:

```
rad-kbench --home "$RADIANCE_HOME" --kernels libref:libr3d
```

`--all-rows` runs every row whose constraints hold, not only the one selection picks, which is how
tunable arms the tuned defaults never reach get measured. `--coverage DIR --coverage-write`
records the rows a fixture reaches, so a row that stops being reachable fails the run; the census
is [`kbench_rows_kernels_libr3d.txt`](../data/kbench_rows/kbench_rows_kernels_libr3d.txt), written
by the same run.

**A fixture covers a checkpoint, not the library.** A fixture is generated from the bands a
recorded checkpoint issues, so a row can be correct and absent from the census: the base fixture
has no `w2a8` band above M=16. Record one fixture per served checkpoint; `rad-kbench` records one
from a model (reading only the tables) and widens every case into the constraints of every row
under test:

```
rad-kbench -m /path/to/served.rad --record "$RADIANCE_HOME/kb-served.rkb"
rad-kbench --fixture "$RADIANCE_HOME/kb-served.rkb" --record-rows "$RADIANCE_HOME/kbrows.rkb" \
           --kernels libr3d,libref
rad-kbench --fixture "$RADIANCE_HOME/kbrows.rkb" --kernels libref:libr3d --all-rows \
           --no-cache --max-cases 2 --max-bytes 1024 --seed 42
```

The first command checks the served checkpoint's own bands against the reference on the
container's real weight bytes. The second and third take each case to the M and `q_len` values no
other harness reaches (the prefill and decode bands on the same bytes) and compare the whole
planes. The gates test a built binary, not the commit: build a clean export of the commit on the
target before trusting the gates for that commit.
