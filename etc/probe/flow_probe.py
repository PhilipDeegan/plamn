#!/usr/bin/env python3
"""Flow probe prototype (standalone, no simulation): where a step's particle arrivals land, per
patch face, from probes on the harris stock case's level 0 (etc/bench/stock/harris.py's input:
its model declared, no simulation run).

  Probes: a cell at the centre of each s^dim block, s from the tagger's criterion on B
  (inc/plamn/amr/tagging.hpp: |f(c+1) - f(c)| / (1 + |f(c)|), the largest over components and
  directions): 1 at or above the threshold, 2 above a tenth of it, 4 elsewhere.
  Each probe loads k particles in its cell with the simulation's own Maxwellian load
  (plamn.particles, a one cell layout: the first k of the cell's draws, as a simulation with the
  same seed loads them at that level) and pushes them one step (Boris here, the initial E from
  Ohm's law and B at the probe):
  the expected crossings of a face, per particle, its |v| dt / dl when moving that way (a
  particle's position uniform in the cell), the position's randomness taken out (one step moves a
  particle a few thousandths of a cell: counting crossers would need millions of draws).
  A patch face's weight: the arrivals through it, from the probes nearest its cells on both sides
  (the face's outside neighbours'). L1 and L2 faces read the L0 probes (a step crosses the same
  fraction of a cell on every level: dt and dl both halve), and are compared with their own
  probes at their resolution (--check-levels).

  PYTHONPATH=.:<pyphare wrangler>/pyphare:etc/bench/stock python3 etc/probe/flow_probe.py \
      [--k 5] [--seed 12] [--layout SoAChunked] [--allocator CPU] [--check-levels]
  (the 3D module of that layout and allocator built)
"""

import argparse

import harris  # etc/bench/stock
import numpy as np

import plamn
import plamn.particles as pp

DL, DT = harris.DL, harris.DT
CELLS = tuple(harris.cells_of(3, 3))  # 3D L2's level 0
PATCH = 20
THRESHOLD = 0.1
ACROSS = 1  # the sheets across y


class Model:
    """harris's declared model (no simulation): its profiles, its protons' entry, the module"""

    def __init__(self, layout, allocator, seed):
        sim = harris.config(3, 3, layout, allocator, steps=1, ppc=100)
        md = sim.model.model_dict
        self.density = md["protons"]["density"]
        self.b = [md[c] for c in ("bx", "by", "bz")]
        self.entry = dict(md["protons"])
        if seed is not None:
            self.entry["init"] = {"seed": seed}
        self.module = plamn.cpp_lib(sim)

    def B(self, x, y, z):
        return np.stack([np.broadcast_to(f(x, y, z), np.shape(x)) for f in self.b], axis=-1)

    def velocities(self, cell, level, dl, k):
        """the first k particles' velocities of cell (level's index space) as the simulation
        loads them"""
        entry = dict(self.entry, nbrParticlesPerCell=k)
        layout = pp.patch_layout(self.module, cell, cell, [dl] * 3, level=level)
        comps = pp.maxwellian(self.module, layout, "protons", entry).components()
        w = np.asarray(comps["weight"])
        return np.stack([np.asarray(comps[f"v_{c}"])[w > 0] for c in "xyz"], axis=-1)


def centres(cells, dl):
    axes = [(np.arange(n) + 0.5) * dl for n in cells]
    return np.meshgrid(*axes, indexing="ij")


def E_of(model, cells, dl):
    """the initial E: Ohm's law with Vi = 0, Te = 0: E = (J x B) / n + eta J (hyper resistivity
    left out), J = curl B, on cell centres (central differences)"""
    x, y, z = centres(cells, dl)
    b = model.B(x, y, z)
    g = [np.gradient(b[..., i], dl, axis=(0, 1, 2)) for i in range(3)]  # g[i][d] = dBi/dxd
    J = np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]], axis=-1)
    n = model.density(x, y, z)[..., None]
    return np.cross(J, b) / n + 0.001 * J


def criterion(model, cells, dl):
    """the tagger's, unthresholded: the largest relative jump of B's components to the next cell"""
    x, y, z = centres(cells, dl)
    b = model.B(x, y, z)
    v = np.zeros(cells)
    for i in range(3):
        f = b[..., i]
        for d in range(3):
            jump = np.abs(np.diff(f, axis=d)) / (1 + np.abs(np.take(f, range(f.shape[d] - 1), d)))
            pad = [(0, 0)] * 3
            pad[d] = (0, 1)
            v = np.maximum(v, np.pad(jump, pad))
    return v


def probes(model, level, cells, dl, dt, k, stride_of):
    """per probe: its cell, the expected crossings per particle per step through each face
    (6: -x, +x, -y, +y, -z, +z), from k particles pushed a step"""
    crit = criterion(model, cells, dl)
    E = E_of(model, cells, dl)
    out_cells, out_flux = [], []
    # blocks of the coarsest stride, each split by the stride its criterion asks for
    big = 4
    for bx in range(0, cells[0], big):
        for by in range(0, cells[1], big):
            for bz in range(0, cells[2], big):
                blk = crit[bx:bx + big, by:by + big, bz:bz + big]
                s = stride_of(blk.max())
                for ox in range(0, big, s):
                    for oy in range(0, big, s):
                        for oz in range(0, big, s):
                            c = (bx + ox + s // 2, by + oy + s // 2, bz + oz + s // 2)
                            if any(c[d] >= cells[d] for d in range(3)):
                                continue
                            xyz = [(c[d] + 0.5) * dl for d in range(3)]
                            v = model.velocities(c, level, dl, k)
                            b, e = model.B(*xyz), E[c]
                            # Boris, q/m = 1
                            vm = v + 0.5 * dt * e
                            t = 0.5 * dt * b
                            vp = vm + np.cross(vm + np.cross(vm, t), 2 * t / (1 + t @ t))
                            v = vp + 0.5 * dt * e
                            f = np.empty(6)
                            for d in range(3):
                                f[2 * d] = np.maximum(-v[:, d], 0).mean() * dt / dl
                                f[2 * d + 1] = np.maximum(v[:, d], 0).mean() * dt / dl
                            out_cells.append(c)
                            out_flux.append(f)
    return np.array(out_cells), np.array(out_flux)


def stride_of(c):
    return 1 if c >= THRESHOLD else 2 if c >= THRESHOLD / 10 else 4


def nearest(pc, cells):
    """per cell, its nearest probe (index)"""
    from scipy.spatial import cKDTree

    x, y, z = np.meshgrid(*[np.arange(n) for n in cells], indexing="ij")
    _, idx = cKDTree(pc).query(np.stack([x, y, z], -1).reshape(-1, 3))
    return idx.reshape(cells)


def face_weights(box, owner, flux):
    """a patch box's 6 faces: arrivals per step through each, per face cell: the
    neighbours across the face moving in, read from their nearest probes (clamped at the domain:
    a level border's ghosts alike)"""
    lo, hi = np.array(box[0]), np.array(box[1])
    cells = owner.shape
    w = np.zeros(6)
    for d in range(3):
        for side, (cell_d, into) in enumerate(((lo[d] - 1, 2 * d + 1), (hi[d] + 1, 2 * d))):
            sl = [slice(lo[i], hi[i] + 1) for i in range(3)]
            sl[d] = int(np.clip(cell_d, 0, cells[d] - 1))
            w[2 * d + side] = flux[owner[tuple(sl)], into].mean()  # per face cell
    return w


def patches(lo, hi):
    """a box cut in PATCH a side"""
    out = []
    for x in range(lo[0], hi[0] + 1, PATCH):
        for y in range(lo[1], hi[1] + 1, PATCH):
            for z in range(lo[2], hi[2] + 1, PATCH):
                a = (x, y, z)
                b = tuple(min(a[i] + PATCH - 1, hi[i]) for i in range(3))
                out.append((a, b))
    return out


def level_boxes(level):
    """harris.py's refinement bands, in the level's index space (L1, L2): each defined in the
    coarser level's space (half width across in L0 cells, margin from the edges), then refined"""
    half, margin = {1: (5, 1), 2: (3, 3)}[level]
    ratio = 2 ** (level - 1)  # the coarser level's to L0's
    boxes = []
    for centre in (0.3, 0.7):
        c = round(centre * CELLS[ACROSS])
        lower = [margin] * 3
        upper = [n * ratio - 1 - margin for n in CELLS]
        lower[ACROSS], upper[ACROSS] = (c - half) * ratio, (c + half) * ratio - 1
        boxes.append(([2 * v for v in lower], [2 * v + 1 for v in upper]))
    return boxes


def report(name, ws):
    ws = np.array(ws)
    r = ws.max(1) / ws.min(1)
    share = ws / ws.sum(1, keepdims=True)
    axes = share.reshape(-1, 3, 2).sum(-1).mean(0)
    print(f"{name}: {len(ws)} patches, faces max/min: median {np.median(r):.3f} max {r.max():.3f};"
          f" share by axis x {axes[0]:.3f} y {axes[1]:.3f} z {axes[2]:.3f} (even: 0.333)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None, help="default: harris's")
    ap.add_argument("--layout", default="SoAChunked")
    ap.add_argument("--allocator", default="CPU")
    ap.add_argument("--check-levels", action="store_true")
    a = ap.parse_args()
    model = Model(a.layout, a.allocator, a.seed)

    pc, flux = probes(model, 0, CELLS, DL, DT, a.k, stride_of)
    print(f"L0: {len(pc)} probes over {np.prod(CELLS)} cells, {a.k} particles each")
    owner = nearest(pc, CELLS)
    exact = np.sqrt(0.5) * DT / DL / np.sqrt(2 * np.pi)  # T = 0.5: <v+> = vth / sqrt(2 pi)
    print(f"  per face per step: mean {flux.mean():.2e} (closed form at T=0.5: {exact:.2e}),"
          f" probe sd {flux.std():.2e}")
    report("L0 patches", [face_weights(p, owner, flux) for p in patches((0, 0, 0), [n - 1 for n in CELLS])])

    for level in (1, 2):
        ws = []
        for lo, hi in level_boxes(level):
            for p in patches(lo, hi):
                # the level's cells onto L0's (ratio 2^level)
                r = 2**level
                l0 = ([v // r for v in p[0]], [v // r for v in p[1]])
                ws.append(face_weights(l0, owner, flux))
        report(f"L{level} patches from L0 probes", ws)

    if a.check_levels:
        for level in (1, 2):
            r = 2**level
            cells = tuple(n * r for n in CELLS)
            # the level's own probes inside its bands only (the rest: empty)
            print(f"L{level} own probes: {np.prod(cells)} cells (stride 4+), drawing...")
            pcl, fl = probes(model, level, cells, DL / r, DT / r, a.k, lambda c: 4)
            ownl = nearest(pcl, cells)
            ws = [face_weights(p, ownl, fl) for lo, hi in level_boxes(level) for p in patches(lo, hi)]
            report(f"L{level} patches from L{level} probes", ws)


if __name__ == "__main__":
    main()
