# libavx

AVX-512/AVX2 host kernels. Build and contribution commands below describe the current
source interface; historical tuning reports are consolidated in
[TASKS.md](../TASKS.md). Operation contracts are in
[OPS.md](../docs/OPS.md); plugin interfaces are in [PLUGIN.md](../docs/PLUGIN.md).

## Checking another host library

`rad-avx-check` checks any host kernel library against libref, without a GPU and without the
engine:

    rad-avx-check --ref <prefix>/share/radiance/kernels/libref.so --avx path/to/mylib.so

A library not named `libavx` is checked as a host library rather than held to libavx's contract:

- Schemas must agree with libref's wherever both declare an op, since the loader refuses the
  plugin otherwise. Ops libref does not declare have no oracle and are not checked.
- Coverage is reported: the libref ops the library has no host row for are listed, and every table
  and hand-built case for them is left out. A row that returns `RAD_E_UNSUPPORTED` still fails, for
  the reason above.
- Each case runs on the row the selector would choose: the host row whose constraints the
  geometry meets, highest priority first. A case no row admits is counted, not failed. Device rows
  are never launched; the checker passes host pointers.
- The ISA sweep needs `avx_isa_force`, and the threaded rerun `avx_par_force`. Without them the
  library is checked once, at the level it picks for itself, on the thread count it picks.
- The file-backed gather and its init are libavx's own and do not run.

Everything else applies unchanged: the tolerances, guard bytes, unchanged inputs, exact ids, the
vacuity check and the exhaustive conversions (when the library has `cast`).
