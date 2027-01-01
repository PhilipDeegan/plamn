# Running from C++

A simulation can run with no Python and no dict: a C++ input builds `input::Simulation` and hands
it to `plamn::run<opts>` (`simulator/run.hpp`). `run` makes the `Simulator`, initializes it, and
advances it until it is finished. It returns the initialization's and the steps' wall time, the
number of steps, and each level's particles at the end. MPI and damn's session belong to the
caller's `main`: started before, ended after.

## Profiles

A Python input's profiles are numpy functions of the coordinate arrays. A C++ input's are
functions of one point, made into the input's `Profile` by `input::profile`
(`input/profiles.hpp`):

```cpp
auto const density = [=](double, double const y) { return .4 + 1 / std::pow(std::cosh(y / L), 2); };
pop.density        = input::profile(density);   // f(x), f(x, y) or f(x, y, z)
pop.bulk_velocity  = {input::constant(0), input::constant(0), input::constant(0)};
```

`profile` calls the function at every point the initializers ask for. A profile's value depends
on its point's coordinates only, as every profile does, so there are no whole-array temporaries
to avoid. Its arity must be the simulation's dimension, and a profile called with another number
of coordinates throws. These profiles are not Python callables (`Profile::python` is false), so
the initialization runs them on the thread pools.

## The inputs

`etc/exec/harris_2d.cpp` is the 2D Harris of `tst/plamn/python/test_hybrid_refinement.py`, with
pyphare's defaults where the Python input gives none. Built and run:

```sh
mkn build -p exec_harris_2d -dKOqa "-O3 -march=native" -t 4 -x res/mkn/mpi
mpirun -n 2 bin/exec_harris_2d/exec_harris_2d --steps 10 --levels 2 --pools 2
```

`--steps`, `--levels` (1: level 0 only, else tagging on B), `--cells X Y`, `--pools`,
`--threads` (each rank's thread pools and a pool's threads: the input's threading), and
`--finer`, `--coarse` (the work groups' threads, `execution.groups`; none by default, and
`--coarse` needs `--finer`). Counts are whole numbers. Its two
levels and their particles after 5 steps are the Python input's: 200000 on level 0, 256008 on
level 1.

`etc/exec/fk_1d.cpp` is a 1D fully kinetic plasma: protons and electrons (mass ratio 25,
c/V_A 10) in a uniform B along x, neutral, the electrons' bulk velocity along x rippled. The
ripple's E_x mode oscillates at the plasma frequency: the run measures it from the mode's zero
crossings (`plamn::run`'s `after_step`), and fails 3% off the leapfrog's Bohm-Gross frequency.
Built and run:

```sh
mkn build -p exec_fk_1d -dKOqa "-O3 -march=native" -t 4 -x res/mkn/mpi
mpirun -n 2 bin/exec_fk_1d/exec_fk_1d --steps 100 --pools 2
```

`--steps`, `--cells`, `--ppc`, `--pools`, `--threads`. It is periodic, so its particles stay at
2 x cells x ppc. Its 600 steps measure 50.77 for 51.02, the same on any ranks and pools.
