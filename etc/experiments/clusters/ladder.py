"""clusters coupling lag against lockstep: each lag's run after the steps, its largest difference
per level from the run in lockstep (no lag, no worker groups), every rank's

    PYTHONPATH=<plamn>:<pyphare> mpirun -n 3 python3 -u ladder.py steps margin ppc cold lags...

GROUPS=finer,coarse QUANTUM= CHUNKS=finer,coarse SEGMENTS= RETUNE=: the lagged runs' work_mode
groups and clusters coupling retune (none: the thread pools)
"""

import os
import sys

import numpy as np


def main(argv):
    from tst.plamn.python import test_cluster_sets as cs

    steps, margin, ppc, cold = (int(a) for a in argv[1:5])
    lags = [int(a) for a in argv[5:]]
    cs.ph.startMPI()
    kw = cs.lagged(steps=steps, ppc=ppc, cold=bool(cold))
    ref = cs.run(cs.ph.clusters(mode="coupling", margin=margin), **dict(kw))
    if groups := os.environ.get("GROUPS"):
        kw["work_mode"] = cs.ph.work_mode(
            clusters=True,
            groups=tuple(int(g) for g in groups.split(",")),
            quantum=int(os.environ.get("QUANTUM", "0")),
            segments=int(os.environ.get("SEGMENTS", "0")),
            chunks=tuple(int(c) for c in os.environ.get("CHUNKS", "0,0").split(",")),
        )
    retune = int(os.environ.get("RETUNE", "0"))
    for lag in lags:
        clusters = cs.ph.clusters(
            mode="coupling", margin=margin, lag=lag, retune=retune
        )
        got = cs.run(clusters, **kw)
        diff = {}
        for level in ("L0", "L1"):
            keys = [k for k in ref if k.startswith(level)]
            diff[level] = max(
                (float(np.max(np.abs(ref[k] - got[k]), initial=0)) for k in keys),
                default=0,
            )
        print(
            f"ppc {ppc} cold {cold} steps {steps} margin {margin} lag {lag}: "
            f"L1 {diff['L1']:.3e}  L0 {diff['L0']:.3e}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main(sys.argv))
