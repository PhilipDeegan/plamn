#!/usr/bin/env python3
"""Builds plamn's python simulator modules: one per build permutation, from the py_sim profile

    ./mkn.py                              # 1D, interp 1: plamn_cpp_1_1_2_AoSMapped_CPU
    ./mkn.py --dim 1 2 --interp 1 2       # every combination
    ./mkn.py --dim 2 --refined 5          # a refined particle number other than the default
    ./mkn.py --dim 2 -- -W                # anything after -- goes to mkn
    ./mkn.py --scope-flags 1=time,mem,perf_all 2=time,perf_all   # phlop per scope metrics
    ./mkn.py --sync-pools                 # damn's thread pools run tasks on the calling thread
    ./mkn.py --dim 2 --diag-doubles       # diagnostics in double precision, as PHARE_DIAG_DOUBLES=1
    ./mkn.py --dim 2 --cell-jump 1        # jump 1 ghost widths (particles may move 1 cell a step)
    ./mkn.py --mhd                        # MHD only, 1D: plamn_cpp_1_AoS_CPU_Linear_VanLeer_Rusanov
    ./mkn.py --mhd --limiter VanLeer MinMod   # every combination of the MHD choices
    ./mkn.py --layout SoAChunked --delta fixed4 --v float   # the ions' particle precision:
                                          #  plamn_cpp_1_1_2_SoAChunked_CPU_ions_d_fixed4_v_float_fp64

The permutation is a generated header, bin/gen/<module>/plamn_sim_opts.hpp (see
src/python3/default/plamn_sim_opts.hpp), first on the include path
and the module named as plamn looks for it: plamn_cpp_<dim>_<interp>_<refined>_<layout>_<alloc>,
pyphare's simulator id; MHD only (--mhd, no hybrid: interp 0), pyphare's MHD id
plamn_cpp_<dim>_<layout>_<alloc>_<reconstruction>_<limiter>_<riemann> (the time
integration scheme and Hall are run time choices). A particle precision other than the default
(--delta, --v, --compute: plamn/particle_precision.py) adds _ions_d_<delta>_v_<v>_<compute> to
the hybrid id. Run from the plamn root; py_etc is built once first unless --no-etc.
The modules use MPI: built with res/mkn/mpi's settings (mpicxx) unless -x is given after --.
On a free-threaded Python (the one mkn's lang.python3 builds for: $PYTHON3_HOME's, else python3
on PATH; its sysconfig's Py_GIL_DISABLED) everything is built with -DNB_FREE_THREADED, nanobind
too (mkn's -a reaches the dependencies): its modules then leave the GIL off when imported.

Scopes (DAMN_LOG_SCOPE(level, "name")) up to --log-level (default 2) are phlop scopes; what each
level records is chosen at build time with --scope-flags <level>=<any of time,mem,perf_light,
perf_all,io> (default: time), and at run time: PLAMN_SCOPE_TIMING=1 writes .phare/timings/rank.<r>.txt,
PHLOP_SCOPE_MEM=1 adds memory, PHLOP_SCOPE_IO=1 the thread's I/O (/proc/thread-self/io),
PHLOP_PERF_LIGHT / PHLOP_PERF_ALL hardware counters (see
damn/core/def/phlop.hpp); python3 -m phlop.timing.scope_timer times|perf|variance reads them.
Hardware counters count the calling thread: --sync-pools (DAMN_THREAD_POOL_SYNC) for serial
numbers that include the pools' work.
"""

import argparse
import functools
import importlib.util
import itertools
import os
import shlex
import shutil
import subprocess
import sys

# pyphare's valid refined particle numbers, the first being the default
# (pyphare/pharein/simulation.py valid_refined_particle_nbr)
VALID_REFINED = {
    1: {1: [2, 3], 2: [2, 3, 4], 3: [2, 3, 4, 5]},
    2: {1: [4, 5, 8, 9], 2: [4, 5, 8, 9, 16], 3: [4, 5, 8, 9, 25]},
    3: {
        1: [6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27],
        2: [6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27, 64],
        3: [6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 26, 27, 125],
    },
}
# plamn::core::LayoutMode (core/data/particles/particles_def.hpp)
LAYOUTS = ["AoS", "AoSMapped", "AoSCMTS", "AoSTS", "AoSPC", "SoA", "SoATS", "AoSPCTS",
           "SoAChunked", "AoS4SoAChunked", "SoAChunkedWinTS"]
ALLOCATORS = ["CPU", "GPU_UNIFIED"]


def _particle_precision():
    """plamn/particle_precision.py, loaded by path: importing plamn needs plamn_etc built"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plamn",
                        "particle_precision.py")
    spec = importlib.util.spec_from_file_location("plamn_particle_precision", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


particle_precision = _particle_precision()


def module_name(dim, interp, refined, layout, allocator, precision=None):
    suffix = precision.suffix() if precision is not None else ""
    return f"plamn_cpp_{dim}_{interp}_{refined}_{layout}_{allocator}{suffix}"


def fk_module_name(dim, interp, layout, allocator, precision=None):
    """a fully kinetic simulation's: every species particles, electrons included"""
    suffix = precision.suffix() if precision is not None else ""
    return f"plamn_cpp_fk_{dim}_{interp}_{layout}_{allocator}{suffix}"


def mhd_module_name(dim, layout, allocator, reconstruction, limiter, riemann):
    """pyphare's simulator id of an MHD only simulation (pyphare/cpp/__init__.py)"""
    return f"plamn_cpp_{dim}_{layout}_{allocator}_{reconstruction}_{limiter}_{riemann}"


def coupled_module_name(dim, interp, refined, layout, allocator, reconstruction, limiter,
                        riemann, precision=None):
    """MHD and hybrid levels in one simulation (AMR/max_mhd_level): the hybrid id, then MHD's"""
    return (
        f"{module_name(dim, interp, refined, layout, allocator, precision)}_{reconstruction}_"
        f"{limiter}_{riemann}"
    )


# the MHD choices ported (plamn::solver::mhd::reconstruction static_asserts the rest)
RECONSTRUCTIONS = ["Constant", "Linear", "WENO3", "WENOZ", "MP5"]
LIMITERS = ["VanLeer", "MinMod", "None"]  # None: the non linear reconstructions
RIEMANNS = ["Rusanov", "HLL", "HLLD"]


def has_name_option():
    """mkn's -N/--name (build directory bin/<name> for the profile): newer than some mkn builds"""
    try:
        help_text = subprocess.run(["mkn", "-h"], capture_output=True, text=True, check=False)
        return "-N/--name" in help_text.stdout
    except OSError:
        return False


# mkn's -O: bare is level 9 (-O3 and -march=native -mtune=native: this machine's CPU only);
#  --optimise N for modules run elsewhere (CI artifacts: built on one runner, run on another)
OPTIMISE = ["-O"]


# the simulator a module is built for: its SimOpts, written as src/python3/plamn_sim.cpp reads them
#  (the default: src/python3/default/plamn_sim_opts.hpp); an -I to its directory
SIM_OPTS = """#ifndef PLAMN_SIM_OPTS_HPP
#define PLAMN_SIM_OPTS_HPP

// generated by ./mkn.py for {name}

#include "plamn/simulator/simulator_def.hpp"

#define PLAMN_SIM_MODULE {name} // NB_MODULE's name: a token

namespace plamn::python3
{{
auto constexpr sim_opts
    = plamn::SimOpts{{.dimension           = {dim},
                     .interp_order        = {interp},
                     .nbRefinedPart       = {refined},
                     .layout_mode         = plamn::core::LayoutMode::{layout},
                     .alloc_mode          = damn::AllocatorMode::{allocator},
                     .reconstruction_type = plamn::MHDOpts::ReconstructionType::{reconstruction},
                     .slope_limiter_type  = plamn::MHDOpts::SlopeLimiterType::{limiter},
                     .riemann_solver_type = plamn::MHDOpts::RiemannSolverType::{riemann},
                     .fully_kinetic       = {fully_kinetic}{species}}};
}} // namespace plamn::python3

#endif // PLAMN_SIM_OPTS_HPP
"""


def sim_opts(name, dim, interp, refined, layout, allocator, reconstruction="MHDOff",
             limiter="MHDOff", riemann="MHDOff", precision=None, fully_kinetic=False):
    gen = os.path.join("bin", "gen", name)
    os.makedirs(gen, exist_ok=True)
    species = precision.species() if precision is not None else ""
    if species:
        species = f",\n                     .species             = {species}"
    text = SIM_OPTS.format(name=name, dim=dim, interp=interp, refined=refined, layout=layout,
                           allocator=allocator, reconstruction=reconstruction, limiter=limiter,
                           riemann=riemann, species=species,
                           fully_kinetic="true" if fully_kinetic else "false")
    path = os.path.join(gen, "plamn_sim_opts.hpp")
    # rewritten only when it changes: its time stamp is what mkn rebuilds by
    was = None
    if os.path.exists(path):
        with open(path) as f:
            was = f.read()
    if was != text:
        with open(path, "w") as f:
            f.write(text)
    # relative: mkn compiles from the project root, and a checkout path with spaces would split
    #  in -a
    return f"-I{gen}"


@functools.cache
def free_threaded():
    """whether the Python mkn's lang.python3 builds for ($PYTHON3_HOME/bin/python3, else python3
    on PATH, as it looks for it) is free threaded: nanobind is then built so (NB_FREE_THREADED),
    the libnanobind the modules link and the modules alike (they must agree)"""
    home = os.environ.get("PYTHON3_HOME")
    python = os.path.join(home, "bin", "python3") if home else shutil.which("python3")
    if not python:
        raise SystemExit("mkn.py: no python3 for mkn's lang.python3 ($PYTHON3_HOME or PATH)")
    query = "import sysconfig; print(int(bool(sysconfig.get_config_var('Py_GIL_DISABLED'))))"
    out = subprocess.run([python, "-c", query], capture_output=True, text=True, check=True)
    return out.stdout.strip() == "1"


def mkn(profile, extra, jobs, defines=(), out=None, own_dir=False):
    # mkn builds an object again when its compile command changed, or a file the compile read
    #  (the compiler's dependency file: the source, its headers): a write time or size changed,
    #  then the content's hash (maiken's records, bin/<profile>/.mkn/deps). A permutation's own
    #  command so rebuilds another's objects in a shared bin/<profile>: each builds in its own
    #  directory (-N), or, with an mkn without -N, in a cleaned bin/<profile> (ccache keeps it
    #  cheap)
    cmd = ["mkn"]
    if own_dir and not has_name_option():
        cmd += ["clean"]
    cmd += ["build", "-p", profile, "-dK", *OPTIMISE, "-t", str(jobs)]
    if own_dir and has_name_option():
        cmd += ["-N", out]
    if out:
        cmd += ["-o", out]
    # mkn takes one -a: extra's (e.g. warning flags after --) merged into the defines'
    extra, args = list(extra), list(defines)
    if free_threaded():
        args.append("-DNB_FREE_THREADED")
    for flag in ("-a", "--arg"):
        while flag in extra:
            at = extra.index(flag)
            args.append(extra[at + 1])
            del extra[at : at + 2]
    if args:
        cmd += ["-a", " ".join(args)]
    cmd += extra
    print("+", shlex.join(cmd), flush=True)
    return subprocess.call(cmd)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dim", type=int, nargs="+", default=[1], choices=[1, 2, 3])
    parser.add_argument("--interp", type=int, nargs="+", default=[1], choices=[1, 2, 3])
    parser.add_argument(
        "--refined", type=int, default=None, help="default: pyphare's first valid one"
    )
    parser.add_argument(
        "--layout", nargs="+", choices=LAYOUTS, help="default AoSMapped; --mhd: AoS (pyphare's)"
    )
    parser.add_argument("--allocator", nargs="+", default=["CPU"], choices=ALLOCATORS)
    parser.add_argument("--mhd", action="store_true", help="MHD only modules (no hybrid)")
    parser.add_argument("--fully-kinetic", action="store_true",
                        help="fully kinetic modules (every species particles, no hybrid)")
    parser.add_argument("--coupled", action="store_true",
                        help="MHD and hybrid modules: MHD levels under hybrid ones")
    parser.add_argument("--reconstruction", nargs="+", default=["Linear"], choices=RECONSTRUCTIONS)
    parser.add_argument("--limiter", nargs="+", default=["VanLeer"], choices=LIMITERS)
    parser.add_argument("--riemann", nargs="+", default=["Rusanov"], choices=RIEMANNS)
    parser.add_argument("--delta", default="double",
                        help="the ions' delta: double, float, fixed<1-6>, trunc<2-8>")
    parser.add_argument("--v", default="double", help="the ions' v: double, float, trunc<2-8>")
    parser.add_argument("--compute", default="fp64", choices=particle_precision.COMPUTES,
                        help="the ions' push and deposit arithmetic (fp64 only so far)")
    parser.add_argument("--no-etc", action="store_true", help="don't build py_etc")
    parser.add_argument("--jobs", type=int, default=8, help="mkn -t (CI: 4)")
    parser.add_argument("--optimise", type=int, default=None,
                        help="mkn -O N (default: bare -O, level 9: -march=native, this CPU only; "
                        "3: portable, for modules run on other machines)")
    parser.add_argument(
        "--scope-print",
        action="store_true",
        help="DAMN_LOG_SCOPE_PRINT: scopes print their names (log_to_file: a file per rank), to compare ranks for deadlocks",
    )
    parser.add_argument(
        "--sync-pools", action="store_true", help="DAMN_THREAD_POOL_SYNC: no pool threads"
    )
    parser.add_argument("--log-level", type=int, choices=[0, 1, 2, 3], help="DAMN_LOG_LEVEL")
    parser.add_argument(
        "--cell-jump",
        type=int,
        help="PLAMN_PARTICLE_ALLOWED_CELL_JUMP (default 2; 1: narrower ghosts)",
    )
    parser.add_argument(
        "--diag-doubles",
        action="store_true",
        help="PLAMN_DIAG_DOUBLES: diagnostics in double precision (PHARE_DIAG_DOUBLES)",
    )
    parser.add_argument(
        "--scope-flags",
        nargs="+",
        default=[],
        metavar="LEVEL=FLAGS",
        help="phlop scope flags per log level, e.g. 1=time,mem,perf_all,io",
    )
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1 :]
    else:
        extra = []
    args = parser.parse_args(argv)
    if args.optimise is not None:
        OPTIMISE[:] = ["-O", str(args.optimise)]
    if args.layout is None:  # pyphare's: an MHD only simulation's model_layout is AoS
        args.layout = ["AoS"] if args.mhd else ["AoSMapped"]
    if "-x" not in extra:
        extra += ["-x", "res/mkn/mpi"]
    try:  # checked before anything builds
        precision = particle_precision.particle_precision(args.delta, args.v, args.compute)
        if args.fully_kinetic and (args.mhd or args.coupled):
            raise ValueError("--fully-kinetic: the fully kinetic model alone")
        if args.mhd and not precision.is_default():
            raise ValueError("particle_precision: MHD only modules have no particles")
        for layout in args.layout:
            precision.check_layout(layout)
    except ValueError as e:
        print(e)
        return 1

    scoping = [] if args.log_level is None else [f"-DDAMN_LOG_LEVEL={args.log_level}"]
    if args.scope_print:  # DAMN_FORCE_LOG_LINE: printed in NDEBUG (-g 0) builds too
        scoping += ["-DDAMN_LOG_SCOPE_PRINT", "-DDAMN_FORCE_LOG_LINE"]
    if args.sync_pools:
        scoping += ["-DDAMN_THREAD_POOL_SYNC=1"]
    if args.diag_doubles:
        scoping += ["-DPLAMN_DIAG_DOUBLES=1"]
    if args.cell_jump is not None:
        scoping += [f"-DPLAMN_PARTICLE_ALLOWED_CELL_JUMP={args.cell_jump}"]
    for flags in args.scope_flags:
        level, _, keys = flags.partition("=")
        valid = {"time", "mem", "perf_light", "perf_all", "io"}
        if level not in ("1", "2", "3") or not keys or not set(keys.split(",")) <= valid:
            print(f"--scope-flags {flags}: <1|2|3>=<any of {','.join(sorted(valid))}>")
            return 1
        scoping += [f"-DDAMN_LOG_SCOPE_FLAGS_{level}={keys}"]

    if not args.no_etc and mkn("py_etc", extra, args.jobs):
        return 1

    if args.mhd:
        for dim, layout, allocator, reconstruction, limiter, riemann in itertools.product(
            args.dim, args.layout, args.allocator, args.reconstruction, args.limiter,
            args.riemann,
        ):
            name = mhd_module_name(dim, layout, allocator, reconstruction, limiter, riemann)
            defines = [sim_opts(name, dim, 0, 0, layout, allocator, reconstruction, limiter,
                                riemann)] + scoping
            if mkn("py_sim", extra, args.jobs, defines, out=name, own_dir=True):
                return 1
        return 0

    for dim, interp, layout, allocator in itertools.product(
        args.dim, args.interp, args.layout, args.allocator
    ):
        valid = VALID_REFINED[dim][interp]
        refined = args.refined if args.refined is not None else valid[0]
        if refined not in valid:
            print(f"refined {refined} is not valid for {dim}D interp {interp}: {valid}")
            return 1
        if args.fully_kinetic:
            name = fk_module_name(dim, interp, layout, allocator, precision)
            defines = [sim_opts(name, dim, interp, refined, layout, allocator,
                                precision=precision, fully_kinetic=True)] + scoping
            if mkn("py_sim", extra, args.jobs, defines, out=name, own_dir=True):
                return 1
            continue
        if not args.coupled:
            name = module_name(dim, interp, refined, layout, allocator, precision)
            defines = [sim_opts(name, dim, interp, refined, layout, allocator,
                                precision=precision)] + scoping
            if mkn("py_sim", extra, args.jobs, defines, out=name, own_dir=True):
                return 1
            continue
        for reconstruction, limiter, riemann in itertools.product(
            args.reconstruction, args.limiter, args.riemann
        ):
            name = coupled_module_name(dim, interp, refined, layout, allocator, reconstruction,
                                       limiter, riemann, precision)
            defines = [sim_opts(name, dim, interp, refined, layout, allocator, reconstruction,
                                limiter, riemann, precision)] + scoping
            if mkn("py_sim", extra, args.jobs, defines, out=name, own_dir=True):
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
