# Layouts stock take: results

A run of each particle layout per context (allocator) and dimension on the same double Harris
sheet (`etc/bench/stock/harris.py`), its runtime and resources. A section per date, newest
first, never edited after: each says what was run (the commits, dirty or not, the machine), so a
result older than a change it depends on reads as stale, not wrong.

The case:

- Patches: 20 cells a side (`patch`, largest = smallest patch size) from the 2026-12-08
  sections with it in their title; before, plamn's default: one patch a level a rank.
- L0: one level, 100^dim cells, 100 particles a cell, 5 steps of 0.001 (1 step, every
  level's substeps, from the sections saying so).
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

## 2026-12-09: 3D L2 serial, one coarse step, WinTS vs PHARE phlop_perf

plamn 0918d6e (stock_take, dirty), damn 8cd2de9 (master, dirty); AMD Ryzen 7 9800X3D 8-Core Processor; run `20261209-143455`.

| ndim | levels | patch | layout | alloc | ranks:pools:threads | exit | init s | step s (mean) | wall s | peak MiB | read MiB | written MiB | most unscoped (s) | rms vs PHARE (B E n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 20 | PHARE | CPU | 1:1:1 | 0 | 2.349 | 49.2800 | 52.9 | 8731 | - | - | `Boris::move_no_bc` 29.14 | - |
| 3 | 3 | 20 | SoAChunkedWinTS | CPU | 1:1:1 | 0 | 3.977 | 44.4780 | 50.2 | 9903 | 174.5 | 28.8 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 12.51 | 1.8e-02 2.4e-02 1.9e-04 |

One core each (1:1:1). Dirty: the tile set selective pack (refine's particle pieces visit only the
tiles near them: pack::items ~9.6 -> ~1 s a step at 8 threads), PR'd separately with the refine
work. PHARE: branch phlop_perf 5b5db99b7, log level 3 (the ion updater's scopes), phlop v0.1.2.
Per phase (s, own): push PHARE Boris 29.3 / plamn move + move_copy 24.1; deposits 10.2 / 8.1;
ghost particles from the coarser level ~3-4.5 / ~2 (refine split + pack); field ghosts 0.8
(fillMagneticGhosts) / 2.7 (refine::fields + pack::values): plamn's deficit; tile sorts 1.8
(plamn only). The 8 core gap (3D L2 12.6 vs 25.1 s) is scaling, not per core cost.

## 2026-12-08: CPU, 20 cell patches, plamn 1 rank x 8 threads, PHARE master 8 ranks

plamn 88ed6fa (stock_take, dirty), damn 8cd2de9 (master); AMD Ryzen 7 9800X3D 8-Core Processor; run `20261208-161150`.

| ndim | levels | patch | layout | alloc | ranks:pools:threads | exit | init s | step s (mean) | wall s | peak MiB | read MiB | written MiB | most unscoped (s) | rms vs PHARE (B E n) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.016 | 0.0010 | 1.1 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 | 2.8e-04 2.2e-02 6.8e-04 |
| 1 | 1 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 0.017 | 0.0010 | 0.9 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 | 2.8e-04 2.2e-02 6.8e-04 |
| 1 | 1 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 0.017 | 0.0010 | 1.2 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 | 2.8e-04 2.2e-02 6.8e-04 |
| 1 | 1 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.060 | 0.0010 | 1.0 | - | - | - | `DiagnosticsManager::dump` 0.00 | - |
| 1 | 1 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 0.017 | 0.0010 | 0.9 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 | 2.8e-04 2.2e-02 6.8e-04 |
| 1 | 1 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.016 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 | 2.8e-04 2.2e-02 6.8e-04 |
| 1 | 3 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.017 | 0.0080 | 1.1 | - | 1.3 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 | 2.8e-04 2.1e-02 6.8e-04 |
| 1 | 3 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 0.018 | 0.0120 | 1.0 | - | 1.1 | 0.3 | `damn::amr::refine` 0.02 | 2.8e-04 2.1e-02 6.8e-04 |
| 1 | 3 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 0.017 | 0.0050 | 1.0 | - | 1.1 | 0.3 | `Simulator::move_ions::push` 0.01 | 2.8e-04 2.1e-02 6.8e-04 |
| 1 | 3 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.042 | 0.0040 | 0.9 | - | - | - | `SolverPPC::moveIons` 0.01 | - |
| 1 | 3 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 0.017 | 0.0070 | 1.0 | - | 1.3 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move` 0.01 | 2.8e-04 2.1e-02 6.8e-04 |
| 1 | 3 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.018 | 0.0070 | 1.1 | - | 1.4 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 | 2.8e-04 2.1e-02 6.8e-04 |
| 2 | 1 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.079 | 0.0500 | 1.4 | 233 | 0.1 | 1.0 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.12 | 9.4e-03 9.5e-03 1.4e-03 |
| 2 | 1 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 0.096 | 0.0240 | 1.2 | 257 | 0.1 | 1.0 | `MaxwellianParticleInitializer::loadParticles` 0.06 | 9.4e-03 9.5e-03 1.4e-03 |
| 2 | 1 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 0.080 | 0.0400 | 1.3 | 234 | 0.1 | 1.0 | `Simulator::move_ions::push` 0.09 | 9.4e-03 9.5e-03 1.4e-03 |
| 2 | 1 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.075 | 0.0100 | 1.0 | - | - | - | `SolverPPC::moveIons` 0.03 | - |
| 2 | 1 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 0.084 | 0.0390 | 1.3 | 225 | 0.2 | 1.0 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.09 | 9.4e-03 9.5e-03 1.4e-03 |
| 2 | 1 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.076 | 0.0130 | 1.1 | 271 | 0.4 | 1.0 | `MaxwellianParticleInitializer::loadParticles` 0.04 | 9.4e-03 9.5e-03 1.4e-03 |
| 2 | 3 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.188 | 2.1020 | 11.6 | 676 | 4.7 | 3.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 4.36 | 2.5e-02 3.0e-02 1.4e-03 |
| 2 | 3 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 0.260 | 1.2910 | 7.8 | 714 | 1.2 | 3.3 | `damn::amr::refine` 1.91 | 2.5e-02 3.0e-02 1.4e-03 |
| 2 | 3 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 0.212 | 1.7930 | 10.2 | 569 | 1.7 | 3.3 | `Simulator::move_ions::push` 3.69 | 2.5e-02 3.0e-02 1.4e-03 |
| 2 | 3 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.078 | 0.3630 | 2.8 | 179 | - | - | `SolverPPC::moveIons` 1.33 | - |
| 2 | 3 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 0.229 | 1.7790 | 10.3 | 619 | 5.9 | 3.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 3.49 | 2.5e-02 3.0e-02 1.4e-03 |
| 2 | 3 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.248 | 0.7550 | 5.3 | 729 | 11.1 | 3.3 | `damn::amr::refine` 0.92 | 2.5e-02 3.0e-02 1.4e-03 |
| 3 | 1 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 6.399 | 10.2150 | 58.6 | 11112 | 0.4 | 44.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 29.28 | 9.5e-03 9.2e-03 1.4e-03 |
| 3 | 1 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 8.128 | 2.4820 | 21.8 | 13873 | 0.1 | 44.3 | `MaxwellianParticleInitializer::loadParticles` 6.40 | 9.5e-03 9.2e-03 1.4e-03 |
| 3 | 1 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 6.126 | 6.5370 | 39.8 | 10304 | 0.2 | 44.3 | `Simulator::move_ions::push` 17.25 | 9.5e-03 9.2e-03 1.4e-03 |
| 3 | 1 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.962 | 1.9840 | 12.0 | 1390 | - | - | `SolverPPC::moveIons` 9.04 | - |
| 3 | 1 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 7.263 | 5.7500 | 37.2 | 9227 | 0.7 | 44.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 9.14 | 9.5e-03 9.2e-03 1.4e-03 |
| 3 | 1 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 5.986 | 2.2810 | 18.8 | 15991 | 3.9 | 44.3 | `SoAChunked::sort` 5.81 | 9.5e-03 9.2e-03 1.4e-03 |
| 3 | 3 | 20 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 4.631 | 69.7550 | 354.7 | 9027 | 5.2 | 28.8 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 153.33 | 2.4e-02 2.8e-02 2.0e-04 |
| 3 | 3 | 20 | AoSCMTS | CPU | 1:1:8 | 0 | 6.041 | 35.1770 | 183.5 | 12683 | 1.2 | 28.8 | `damn::amr::refine` 38.30 | 2.4e-02 2.8e-02 2.0e-04 |
| 3 | 3 | 20 | AoSMapped | CPU | 1:1:8 | 0 | 2.782 | 43.4120 | 221.0 | 7769 | 1.8 | 28.8 | `Simulator::move_ions::push` 90.49 | 2.4e-02 2.8e-02 2.0e-04 |
| 3 | 3 | 20 | PHARE | CPU | 8:1:1 | 0 | 0.837 | 12.6050 | 65.0 | 1380 | - | - | `SolverPPC::moveIons` 51.34 | - |
| 3 | 3 | 20 | SoAChunked | CPU | 1:1:8 | 0 | 4.749 | 42.8260 | 220.1 | 8214 | 7.1 | 28.8 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 57.49 | 2.4e-02 2.8e-02 2.0e-04 |
| 3 | 3 | 20 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 4.945 | 25.1330 | 132.1 | 10567 | 39.8 | 28.8 | `damn::amr::refine` 46.14 | 2.4e-02 2.8e-02 2.0e-04 |

PHARE: master 683c5a583 (~/git/phare/master/build), the same input through pyphare, a rank a
core; its init, peak and I/O are rank 0's alone (an eighth of its work), not comparable to
plamn's single rank. "rms vs PHARE": per level and component, the relative difference of the
rms from PHARE's run of the same case, the largest. Every plamn layout gives the same values:
they compute the same; the difference to PHARE is the codes' (their initial particles differ,
their random draws, so statistical, not a match: float32 diagnostics besides). 3D L2: PHARE's
step 12.6 s, plamn's fastest (SoAChunkedWinTS) 25.1 s. AoSMapped still on one pool (a patch a
pool): 125 patches do not help it under 1:1:8.

## 2026-12-08: CPU, L0 and L2, 1 rank x 1 pool x 8 threads, with this PR's fixes

plamn ac235b5 (stock_take, dirty), damn 8cd2de9 (master); AMD Ryzen 7 9800X3D 8-Core Processor; run `20261208-154217`.

| ndim | levels | layout | alloc | ranks:pools:threads | exit | init s | step s (mean) | wall s | peak MiB | read MiB | written MiB | most unscoped (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.019 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 0.019 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 0.019 | 0.0010 | 1.3 | - | 0.0 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 0.018 | 0.0010 | 1.0 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.018 | 0.0010 | 0.9 | - | 0.1 | 0.1 | `Simulator::dump_vtkhdf_` 0.00 |
| 1 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.019 | 0.0080 | 1.0 | - | 1.3 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 |
| 1 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 0.020 | 0.0120 | 1.1 | - | 1.1 | 0.3 | `damn::amr::refine` 0.02 |
| 1 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 0.019 | 0.0050 | 1.1 | - | 1.1 | 0.3 | `Simulator::move_ions::push` 0.01 |
| 1 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 0.020 | 0.0090 | 1.1 | - | 1.3 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move` 0.01 |
| 1 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.019 | 0.0080 | 1.1 | - | 1.4 | 0.3 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.01 |
| 2 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.072 | 0.0430 | 1.2 | 218 | 0.1 | 0.9 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.10 |
| 2 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 0.087 | 0.0140 | 1.2 | 253 | 0.1 | 0.9 | `MaxwellianParticleInitializer::loadParticles` 0.06 |
| 2 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 0.073 | 0.0410 | 1.3 | 226 | 0.0 | 0.9 | `Simulator::move_ions::push` 0.09 |
| 2 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 0.082 | 0.0380 | 1.2 | 210 | 0.1 | 0.9 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 0.09 |
| 2 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.075 | 0.0220 | 1.2 | 278 | 0.3 | 0.9 | `MaxwellianParticleInitializer::loadParticles` 0.04 |
| 2 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 0.175 | 1.9720 | 11.1 | 741 | 1.3 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 4.08 |
| 2 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 0.245 | 0.8230 | 5.4 | 694 | 1.1 | 3.2 | `ParticlesSynchronisedMover::updateAndDepositDomain_` 0.75 |
| 2 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 0.193 | 1.7890 | 10.3 | 590 | 1.1 | 3.2 | `Simulator::move_ions::push` 3.73 |
| 2 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 0.251 | 1.6550 | 9.7 | 680 | 1.4 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 3.34 |
| 2 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 0.250 | 1.1520 | 7.2 | 790 | 8.6 | 3.2 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 1.69 |
| 3 | 1 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 6.288 | 8.3800 | 49.5 | 14836 | 0.1 | 39.4 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 24.03 |
| 3 | 1 | AoSCMTS | CPU | 1:1:8 | 0 | 7.040 | 2.1990 | 19.6 | 13199 | 0.1 | 39.4 | `MaxwellianParticleInitializer::loadParticles` 5.57 |
| 3 | 1 | AoSMapped | CPU | 1:1:8 | 0 | 5.810 | 6.1600 | 37.7 | 8822 | 0.0 | 39.4 | `Simulator::move_ions::push` 15.77 |
| 3 | 1 | SoAChunked | CPU | 1:1:8 | 0 | 7.386 | 17.4180 | 95.7 | 11706 | 0.1 | 39.4 | `damn::amr::copy<gather_leaving>` 64.98 |
| 3 | 1 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 6.013 | 2.2440 | 18.8 | 14811 | 3.3 | 39.4 | `SoAChunked::sort` 6.65 |
| 3 | 3 | AoS4SoAChunked | CPU | 1:1:8 | 0 | 3.583 | 60.9720 | 309.8 | 7208 | 1.4 | 27.1 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 144.45 |
| 3 | 3 | AoSCMTS | CPU | 1:1:8 | 0 | 4.062 | 25.1450 | 131.4 | 11398 | 1.2 | 27.1 | `damn::amr::refine` 20.43 |
| 3 | 3 | AoSMapped | CPU | 1:1:8 | 0 | 2.673 | 42.5180 | 216.5 | 7125 | 1.1 | 27.1 | `Simulator::move_ions::push` 92.48 |
| 3 | 3 | SoAChunked | CPU | 1:1:8 | 0 | 4.367 | 37.7120 | 194.3 | 8464 | 1.4 | 27.1 | `FlatParallelParticlesSynchronisedMover::updatePopulations::move_copy` 56.31 |
| 3 | 3 | SoAChunkedWinTS | CPU | 1:1:8 | 0 | 4.076 | 19.7110 | 104.2 | 10502 | 21.2 | 27.1 | `damn::amr::refine` 23.57 |

Dirty: the root mkn.yaml only (a profile unrelated to these runs). Against the sections below:
SoAChunkedWinTS's 3D init 344 -> 6.0 s (L0), 26 -> 4.1 s (L2), tile by tile loading; peaks at
3D L2 down with the sorts freeing their old columns (SoAChunkedWinTS 13.7 -> 10.5 GiB,
SoAChunked 10.7 -> 8.5, AoS4SoAChunked 12.0 -> 7.2); step times as before, within a run's noise.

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
