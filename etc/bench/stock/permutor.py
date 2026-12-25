"""Runs a config over permutations of its keys, each run its own process, its runtime stats kept in
a directory of its own:

  <out: .plamn_bench>/<date>/meta.json  what was run where: the commits (plamn, damn; dirty or
                                        not), the machine, the command line
  <out: .plamn_bench>/<date>/<run name>/
      record.json   the run's keys, launch, exit code, wall time
      run.log       its stdout and stderr
      .phare/       its scope timers (timings/rank.N.txt: time, and each scope's I/O if built
                    with it), phlop's runtime stats (stats/rank.N.yaml: cpu, memory, file
                    descriptors, the GPU's), the diagnostics' directory

A run is `mpirun -n <ranks> python3 <script> --permutation <record json>`: MPI ranks and thread
pools vary per run (the simulation's threading knob: pools, threads), a crash ends only its own run.
Keys starting with PHARE_ or PLAMN_ are environment variables of the run, the others the config's
arguments. skip(record) -> True drops a combination (a layout a context does not support).
"""

import datetime
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CHILD_ARG = "--permutation"
LAUNCH_KEYS = ("mpirun", "pools", "threads")


def now():
    return datetime.datetime.now().replace(microsecond=0).strftime("%Y%m%d-%H%M%S")


def is_env(key):
    return key.startswith(("PHARE_", "PLAMN_"))


def run_name(record):
    """a directory name from the record's values, in its keys' order"""
    parts = []
    for key, value in record.items():
        if isinstance(value, (list, tuple)):
            value = "x".join(str(v) for v in value)
        parts.append(f"{key}-{value}")
    return "__".join(parts)


def _git(*args, cwd="."):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return None


def meta():
    """the provenance of a set of runs: results go stale as the code and machine change"""
    repos = {}
    for name, path in (("plamn", "."), ("damn", "tpp/damn")):
        repos[name] = {"commit": _git("rev-parse", "--short", "HEAD", cwd=path),
                       "branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=path),
                       # tracked files changed: the runs may not be the commit's
                       "dirty": bool(_git("status", "--porcelain", "--untracked-files=no",
                                          cwd=path))}
    return {"date": now(), "repos": repos, "host": os.uname().nodename, "cpu": _cpu_model(),
            "cores": os.cpu_count(), "argv": sys.argv}


def execute(config_fn, permutables, launches, skip=None, out=".plamn_bench",
            mpirun="mpirun", monitoring=1, env_of=None, simulator_of=None):
    """env_of(record): the run's extra environment; simulator_of(record): its Simulator class
    (default plamn's)"""
    """parent: every permutation x launch as a child process; child: the one record it was given"""
    if CHILD_ARG in sys.argv:
        return _child(config_fn, monitoring, simulator_of)

    out_dir = Path(out) / now()
    out_dir.mkdir(parents=True)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta(), f, indent=2)
    keys = tuple(key for key, _ in permutables)
    script = Path(sys.argv[0]).resolve()
    failed = []
    for values in itertools.product(*(vals for _, vals in permutables)):
        for launch in launches:
            record = {**dict(zip(keys, values)), **launch}
            if skip and skip(record):
                continue
            failed += _run(script, record, out_dir / run_name(record), mpirun,
                           env_of(record) if env_of else {})
    print(f"{out_dir}: {len(failed)} failed", *failed, sep="\n", flush=True)
    return out_dir


def _run(script, record, run_dir, mpirun, extra_env):
    env = {
        **os.environ,
        **extra_env,
        "PHARE_SCOPE_TIMING": "1",
        "PHLOP_SCOPE_IO": "1",  # scopes built with io (harris.py --builds) record it
        **{k: str(v) for k, v in record.items() if is_env(k)},
    }
    # the child runs in its run directory (its .phare there, no other sweep's): the parent's
    #  relative module paths resolved first
    env["PYTHONPATH"] = ":".join(
        str(Path(p).resolve()) for p in env.get("PYTHONPATH", "").split(":") if p)
    cores = record["pools"] * record["threads"]
    # mpirun binds a rank to one core by default: its pools' threads would share it
    cmd = [mpirun, "-n", str(record["mpirun"]), "--map-by", f"slot:PE={cores}", "--bind-to",
           "core", sys.executable, "-u", str(script), CHILD_ARG, json.dumps(record)]
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True)
    print(run_dir.name, flush=True)
    t0 = time.time()
    with open(run_dir / "run.log", "w") as log:
        code = subprocess.call(cmd, env=env, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    with open(run_dir / "record.json", "w") as f:
        json.dump({**record, "exit_code": code, "wall_s": wall}, f, indent=2)
    if code != 0:
        print(f"  FAILED ({code}), {wall:.1f} s", flush=True)
        return [run_dir.name]
    print(f"  {wall:.1f} s", flush=True)
    return []


def _memory(simulator, when):
    """plamn's memory tree (plamn.memory), rank 0's: the hierarchy's fields and particle arrays
    per level, the rest scratch. Other simulators have none"""
    cpp_sim = getattr(simulator, "cpp_sim", None)
    if not hasattr(cpp_sim, "memory"):
        return
    from plamn import etc, memory

    if etc.mpi_rank() == 0:
        print(f"memory, {when}:\n{memory.tree(cpp_sim)}", flush=True)


def _child(config_fn, monitoring, simulator_of):
    """the run, stepped here (not pyphare's run(): its loop's calls differ between pyphare
    branches): setup and initialization timed, then each step; phlop's monitoring around them"""
    from pyphare.simulator import monitoring as mon

    record = json.loads(sys.argv[sys.argv.index(CHILD_ARG) + 1])
    if simulator_of:
        Simulator = simulator_of(record)
    else:
        import plamn.backend.phare as ph

        Simulator = ph.Simulator
    kwargs = {k: v for k, v in record.items() if k not in LAUNCH_KEYS and not is_env(k)}
    sim = config_fn(**kwargs)
    # plamn's input (plamn/threads.py, a dict made into its spec); PHARE's pyphare never reads it
    sim.threading = {"pools": record["pools"], "threads_per_pool": record["threads"]}
    mon.setup_monitoring(monitoring)
    t0 = time.time()
    simulator = Simulator(sim, log_to_file=False).setup().initialize()
    print(f"init: {time.time() - t0:.3f} s", flush=True)
    _memory(simulator, "after init")
    steps = []
    for _ in range(kwargs["steps"]):  # the config's steps: every record has them
        t = time.time()
        simulator.advance()
        steps.append(time.time() - t)
        print(f"step: {steps[-1]:.3f} s", flush=True)
    print(f"steps: {sum(steps):.3f} s, mean {sum(steps) / len(steps):.3f} s", flush=True)
    _memory(simulator, "after the steps")
    mon.monitoring_shutdown()
    simulator.reset()
