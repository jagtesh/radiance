# libhalo

Strix Halo (`gfx1151`) kernel library. The port uses shared stored layouts with
library-specific kernel implementations. Build with the repository CMake setup
and select the matching kernel plugin; see [the build guide](../docs/GUIDE.md)
and [plugin API](../docs/PLUGIN.md).

Use `halo_selftest`, `rad-kbench` against libref, host tests and real model gates
to qualify a revision. Earlier port/tuning results are historical, not a guarantee
for later patches. [Outstanding qualification and scope](../docs/OPEN_WORK.md#strix-halo);
[chronological history](../TASKS.md#2026-10-28).
