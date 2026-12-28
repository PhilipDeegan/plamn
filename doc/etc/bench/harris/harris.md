# The harris benchmark

`etc/bench/harris/harris.py` times one coarse step of PHARE tiling_gpu's harris
(`tests/simulator/layouts/test_harris_{2,3}d_layouts.py`) on each code: the wall clock of the
setup + initialization and of the step, and the scope timers (`.phare/timings/rank.<r>.txt` in
each code's directory), under each code's switch: `PLAMN_SCOPE_TIMING=1` for plamn,
`PHARE_SCOPE_TIMING=1` for a PHARE build (set per run).

```
etc/bench/harris/harris.py [--codes master pr_1601 plamn] [--ndim 2] [--levels 3]
                           [--steps 1] [--ppc N] [--out DIR] [--tiling-gpu DIR]
                           [--plamn-layouts AoSMapped SoAChunked] [--np N]
                           [--threads N] [--pool-threads N] [--lb-every N] [--warmup N] [--clusters C] [--interp N] [--no-timers] [--plamn DIR] [--work-mode M]
                           [--env K=V ...] [--label L] [--bind B] [--exec FILE]
```

## The runs

One rank (or `--np N` under mpirun, a rank per core, rank 0 reports; no particle counts then),
the pyphare threading defaults. PHARE codes: the AoSMapped layout. plamn: once per
`--plamn-layouts` layout (default AoSMapped), as the code `plamn_<layout>` (needs that layout's
module of the dimension, `./mkn.py --dim 2 --layout SoAChunked`).

The input is tiling_gpu's `config()` itself, loaded from its file: its module settings
(time_step, ppc) are kept but final_time (steps), max_nbr_levels (levels) and nppc (`--ppc`) are
overridden and there are no diagnostics. Keywords a code's pyphare does not know (model_layout,
threading on PHARE master) are dropped, and said so.

One process per code: each has its own pyphare on PYTHONPATH (a PHARE checkout's `build/` and
`pyphare/`; plamn: its root (the plamn package) and PHARE master's pyphare, patched).

`--threads N`: N thread pools per rank: a level's patches a pool each.
`--pool-threads M`: M threads per pool (default 1): a pool's patch over
its threads (a tiled layout's tiles), and N x M graph workers (a level's patches at once); a rank
gets N x M cores. plamn takes them as its input (the child's `threading` knob,
`ph.threading(pools=N, threads_per_pool=M)`); a PHARE build as `PHARE_THREAD_POOLS` and
`PHARE_THREADS_PER_POOL` in its environment. `--no-timers`: no scope timers, as plamn runs a
level's patches serially while they time (threads against ranks need it). `--plamn DIR`: the plamn checkout run (its `plamn` package),
to compare branches.

`--lb-every N`: the input's load balancer every N coarse steps (the input's is every step, with a
0.1% tolerance: patches move nearly every step, and every move rebuilds the copies' plans, the
inter-level ones most: with a finer level that is most of a step). `--warmup N`: N coarse steps
before the timed ones, e.g. the first, which load balances whatever `--lb-every`.
`--clusters all|blocks:N`: plamn's sets per cluster (`ph.clusters`, blocks of `N^dim` cells), a
hybrid level's step a cluster at a time (`work_mode(clusters=True)`).
`--interp N`: the interpolation order (the input's is 1); plamn's module of that order
(`./mkn.py --interp N`), wider ghosts so more overlap to copy.

## Work modes

`--work-mode M`: plamn's work mode (`ph.work_mode`, [work_mode.md](../../../simulator/work_mode.md)),
the copies in flight with the patch work or not. It needs ranks and pools, without scope timers
(which make the patch work serial), e.g. 4 ranks x 3 pools, each work mode:

```
etc/bench/harris/harris.py --codes plamn --np 4 --threads 3 --steps 20 --no-timers \
    --work-mode distance_first_overlaps --label overlap
```

`--env K=V ...` sets the codes' environment, `--label` names the run's directory
(`<code>_<label>`), `--bind` is mpirun's binding: `core` (a rank per `--threads` x `--pool-threads`
cores, the default), `none`, or an Open MPI map-by spec (`slot:PE=4`: 4 cores a rank).

## Over several hosts

`--exec FILE` (or `PLAMN_EXEC`) names an exec file ([exec.md](../../../plamn/exec.md)): the hosts
the ranks go to, how many on each and what wraps them there, e.g. a desktop and a laptop over the
network, the laptop's ranks under a thermal governor. `--np` is then the file's total unless
given.

## Reading the timers

The timers are read with phlop's own command line, from damn's phlop (`tpp/phlop`, phlop's next:
it reads damn's `#clock` lines, PHARE's pinned phlop does not), as printed at the end, e.g.

```
PYTHONPATH=tpp/damn/tpp/phlop python3 -m phlop.timing.scope_timer times <out>/<code>/.phare/timings/rank.0.txt
PYTHONPATH=tpp/damn/tpp/phlop python3 -m phlop.timing.scope_compare <base file> <file>
```
