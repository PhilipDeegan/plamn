"""harris 400x200, levels 0 and 1, AoSMapped: the steady coarse step's time (median, min) after a
warmup step, rank 0 prints

    PYTHONPATH=<plamn>:<pyphare> python3 -Ou harris_steps.py lag groups quantum steps

groups: finer,coarse (work_mode groups) or pool (the thread pools). PATCH= (largest patch, 10),
PPC= (100), CONFIG=file (a config(layout) module instead of the 2D harris: its own cells,
levels, ppc unless CELLS=x,y,z LEVELS= PPC= given), CHUNKS=finer,coarse, RETUNE=, TIMELINE=dir (work_mode timeline); PERF_CTL=fifo: "enable" written to it after the warmup,
"disable" after the steps (perf record -D -1 --control fifo:fifo: the steps sampled only)
"""

import importlib.util
import os
import sys
import time
import types
from pathlib import Path

PLAMN = Path(__file__).resolve().parents[3]
HARRIS = Path(
    "/mkn/git/phare/tiling_gpu/tests/simulator/layouts/test_harris_2d_layouts.py"
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def perf(ctl, what):
    if ctl:
        with open(ctl, "w") as f:
            f.write(what + "\n")


def main(argv):
    lag, groups, quantum, steps = int(argv[1]), argv[2], int(argv[3]), int(argv[4])
    import plamn

    plamn.patch()
    import pyphare.pharein as ph
    from pyphare.simulator.simulator import Simulator, startMPI

    from plamn.clusters import clusters
    from plamn.work_mode import work_mode

    startMPI()
    bench = load(PLAMN / "etc/bench/harris/harris.py", "harris_bench")
    config = os.environ.get("CONFIG")
    module = bench.load_config(Path(config) if config else HARRIS)
    module.final_time = module.time_step * (1 + steps)
    default = {} if config else {"PPC": "100", "CELLS": "400,200", "LEVELS": "2"}
    if ppc := os.environ.get("PPC", default.get("PPC")):
        module.ppc = int(ppc)
    if cells := os.environ.get("CELLS", default.get("CELLS")):
        module.cells = tuple(int(c) for c in cells.split(","))
    patch = int(os.environ.get("PATCH", "10"))
    overrides = {"largest_patch_size": patch}
    if levels := os.environ.get("LEVELS", default.get("LEVELS")):
        overrides["max_nbr_levels"] = int(levels)
    if tag_buffer := os.environ.get("TAG_BUFFER"):
        overrides["tag_buffer"] = int(tag_buffer)
    # the config builds its Simulation from ph: one with these overrides, no load balancing
    proxy = types.ModuleType("pharein_for_config")
    proxy.__dict__.update(ph.__dict__)
    proxy.Simulation = bench.simulation_without_unknown_keywords(ph, overrides, [])
    proxy.LoadBalancer = lambda **kw: ph.LoadBalancer(**{**kw, "every": 1000})
    module.ph = proxy
    ph.global_vars.sim = None
    sim = module.config("AoSMapped")
    if isinstance(sim, tuple):  # the layouts tests' configs: (simulation, ...)
        sim = sim[0]
    sim.model_layout = "AoSMapped"
    retune = int(os.environ.get("RETUNE", "0"))
    sim.clusters = (
        clusters(mode="coupling", lag=lag, retune=retune)
        if lag
        else clusters(mode="coupling", margin=0)
    )
    chunks = os.environ.get("CHUNKS", "0,0")
    kw = {"clusters": True}
    if timeline := os.environ.get("TIMELINE"):
        kw["timeline"] = timeline
    if groups != "pool":
        kw.update(
            groups=tuple(int(g) for g in groups.split(",")),
            quantum=quantum,
            chunks=tuple(int(c) for c in chunks.split(",")),
        )
    sim.work_mode = work_mode(**kw)
    simulator = Simulator(sim, log_to_file=False).setup().initialize()
    simulator.advance()  # plans and the first load balance, untimed
    ctl = os.environ.get("PERF_CTL")
    perf(ctl, "enable")
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        simulator.advance()
        times.append(time.perf_counter() - t0)
    perf(ctl, "disable")
    simulator.reset()
    if int(os.environ.get("OMPI_COMM_WORLD_RANK", "0")) != 0:
        return 0
    times.sort()
    print(
        f"patch {patch} chunks {chunks} retune {retune} lag {lag} groups {groups}: "
        f"median {1e3 * times[len(times) // 2]:.0f} ms min {1e3 * times[0]:.0f} ms over {steps}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
