# Layouts stock take: results

A run of each particle layout per context (allocator) and dimension on the same double Harris
sheet (`etc/bench/stock/harris.py`), its runtime and resources. A section per date, newest
first, never edited after: each says what was run (the commits, dirty or not, the machine), so a
result older than a change it depends on reads as stale, not wrong.

The case:

- L0: one level, 100^dim cells, 100 particles a cell, 5 steps of 0.001.
- L2: three levels, fixed boxes on the two sheets (L1 the band of 5 cells either side of each,
  L2 3 cells either side, across the domain in the other directions); 100^dim cells in 1D and
  2D, 40x80x20 in 3D.
- Diagnostics (E, B, the density, the bulk velocity) written once, at the end.

Modules built by `python3 etc/bench/stock/harris.py --builds`'s commands (`-g 0`, `-O`: this
CPU's instructions, scopes 1 and 2 timed with their I/O); runs by

    PYTHONPATH=.:<pyphare>:<phlop> python3 etc/bench/stock/harris.py --ndim 1 2 3 \
        --max_nbr_levels 1 3 [--allocator CPU GPU_UNIFIED] [--launches ranks:pools:threads]

then `python3 etc/bench/stock/table.py .plamn_bench/<date>` for the section. Columns: init
(setup and initialization), the coarse steps' mean, the run's wall time (the process: python,
imports, MPI), peak memory (rank 0's process, phlop sampling every second: none under a second),
and what rank 0's main thread read and wrote within the outermost scopes (the diagnostics).

## 2026-12-08: CPU, L2, 1 rank x 1 pool x 8 threads

plamn edd248d (wints_level_push, dirty), damn 8cd2de9 (master); AMD Ryzen 7 9800X3D 8-Core Processor; run `20261208-135926`.

| ndim | levels | layout | alloc | ranks:pools:threads | exit | init s | step s (mean) | wall s | peak MiB | read MiB | written MiB | most unscoped (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.022 | 0.0070 | 1.1 | - | 1.3 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 |
| 1 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 0.023 | 0.0120 | 0.9 | - | 1.2 | 0.3 | `damn::amr::refine` 0.02 |
| 1 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 0.030 | 0.0050 | 1.2 | - | 1.1 | 0.3 | `Simulator::move_ions::push` 0.01 |
| 1 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 0.022 | 0.0070 | 1.0 | - | 1.4 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move` 0.01 |
| 1 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.023 | 0.0070 | 1.0 | - | 1.6 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 |
| 2 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.166 | 1.9280 | 10.8 | 934 | 1.4 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 4.17 |
| 2 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 0.224 | 0.6990 | 4.8 | 694 | 1.2 | 3.2 | `Simulator::move_ions::deposit_domain` 0.67 |
| 2 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 0.176 | 1.7130 | 9.7 | 594 | 1.1 | 3.2 | `Simulator::move_ions::push` 3.64 |
| 2 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 0.213 | 1.6060 | 9.5 | 829 | 1.5 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 3.33 |
| 2 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.522 | 0.9960 | 6.9 | 936 | 9.4 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 1.54 |
| 3 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 3.386 | 59.1100 | 300.2 | 11992 | 1.4 | 27.1 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 144.37 |
| 3 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 3.515 | 21.4540 | 112.3 | 11426 | 1.3 | 27.1 | `damn::amr::refine` 17.62 |
| 3 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 2.393 | 40.4730 | 206.0 | 7124 | 1.1 | 27.1 | `Simulator::move_ions::push` 90.22 |
| 3 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 3.848 | 36.2010 | 186.1 | 10727 | 1.5 | 27.1 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 56.49 |
| 3 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 26.206 | 19.0020 | 122.8 | 13666 | 22.3 | 27.1 | `damn::amr::refine` 22.49 |

In 3D, the reference run of etc/ref's harris on the same 40x80x20 cells (tagged levels, not
these boxes; 10 steps) took 27.5 s a coarse step.

## 2026-12-08: CPU, L0, 1 rank x 1 pool x 8 threads

plamn edd248d (wints_level_push, dirty), damn 8cd2de9 (master); AMD Ryzen 7 9800X3D 8-Core Processor; run `20261208-134913`.

| ndim | levels | layout | alloc | ranks:pools:threads | exit | init s | step s (mean) | wall s | peak MiB | read MiB | written MiB | most unscoped (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.015 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 0.016 | 0.0010 | 0.9 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 0.015 | 0.0010 | 1.1 | - | 0.0 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 0.015 | 0.0010 | 0.9 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.017 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 2 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.067 | 0.0410 | 1.1 | 272 | 0.1 | 0.9 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.10 |
| 2 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 0.082 | 0.0120 | 1.3 | 252 | 0.1 | 0.9 | `Simulator::initialize` 0.07 |
| 2 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 0.069 | 0.0380 | 1.3 | 226 | 0.0 | 0.9 | `Simulator::move_ions::push` 0.09 |
| 2 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 0.080 | 0.0370 | 1.2 | 257 | 0.1 | 0.9 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.08 |
| 2 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.360 | 0.0160 | 1.3 | 192 | 0.8 | 0.9 | `Simulator::initialize` 0.31 |
| 3 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 5.932 | 8.1730 | 48.0 | 15406 | 0.1 | 39.4 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 23.83 |
| 3 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 6.758 | 1.9360 | 17.8 | 13165 | 0.1 | 39.4 | `Simulator::initialize` 6.56 |
| 3 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 5.695 | 5.9320 | 36.3 | 8822 | 0.0 | 39.4 | `Simulator::move_ions::push` 15.44 |
| 3 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 6.960 | 17.0320 | 93.5 | 12302 | 0.1 | 39.4 | `damn::amr::copy<gather_leaving>` 62.50 |
| 3 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 344.405 | 1.8860 | 355.5 | 18621 | 8.2 | 39.4 | `Simulator::initialize` 336.32 |

SoAChunkedWinTS's 3D init: 336 s of Simulator::initialize outside its child scopes (no
scopes inside initialization then): being located.
