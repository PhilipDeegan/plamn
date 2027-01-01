"""a hierarchy's field on its finest level's mesh: each level's points where no finer level has
any, interpolated onto the finest level's cell centres over the whole domain

levels: per level, coarsest first, (points (n, ndim) in physical coordinates, values (n,)), as
level_fields (a live simulator) and levels_from_json (etc/exec's dumps) make them. dx: level 0's
cell width, cells: level 0's cells per direction; the refinement ratio is 2

    levels, dx, cells, t = finest_mesh.levels_from_json("dump/100.json", "EM_B_y")
    x, values = finest_mesh.finest(levels, dx, cells)              # every direction
    (u, v), plane = finest_mesh.finest_slice(levels, dx, cells, axis=2, at=1.5)   # 3D: a plane
"""

import json

import numpy as np


def level_fields(cpp, name):
    """per level: (points (n, ndim), values), every rank's (collective), from a simulator module's
    Simulator (level_field)"""
    from .amr import level_points

    dx0 = np.asarray(cpp.cell_width(), dtype=float)
    out = []
    for ln in range(cpp.n_levels()):
        boxes, values, dual = cpp.level_field(name, ln)
        points = level_points(boxes).astype(float).reshape(-1, len(dx0))
        dx = dx0 / 2**ln
        out.append(((points + 0.5 * np.asarray(dual)) * dx, np.asarray(values)))
    return out


def levels_from_json(path, name):
    """(levels, dx, cells, time) of quantity name in a level fields file (etc/exec's
    level_fields_json.hpp: per level disjoint boxes, each box's values in C order)"""
    with open(path) as f:
        dump = json.load(f)
    dx0 = np.asarray(dump["cell_width"], dtype=float)
    levels = []
    for ln, level in enumerate(dump["fields"][name]):
        rows = [
            np.stack(np.meshgrid(*[np.arange(lo, up + 1) for lo, up in zip(lower, upper)],
                                 indexing="ij"), axis=-1).reshape(-1, len(dx0))
            for lower, upper in level["boxes"]
        ]
        points = np.concatenate(rows).astype(float) if rows else np.empty((0, len(dx0)))
        shift = 0.5 * np.asarray(level["dual"], dtype=float)
        levels.append(((points + shift) * dx0 / 2**ln, np.asarray(level["values"], dtype=float)))
    level0 = dump["fields"][name][0]
    cells = np.zeros(len(dx0), dtype=int)
    for _, upper in level0["boxes"]:  # level 0's last point: a primal node at cells, a dual one
        cells = np.maximum(cells, np.asarray(upper) + np.asarray(level0["dual"], dtype=int))
    return levels, dx0, cells, float(dump["time"])


def flat_finest(levels, dx, with_level=False):
    """(points (n, ndim), values[, each point's level]): each level's points where the next
    finer level has none within half its cell (in every direction), the finest level's all
    (from the points: no boxes needed)"""
    from scipy.spatial import cKDTree

    points, values = [levels[-1][0]], [levels[-1][1]]
    which = [np.full(len(levels[-1][1]), len(levels) - 1)]
    for ln in range(len(levels) - 2, -1, -1):
        x, v = levels[ln]
        finer = levels[ln + 1][0]
        if len(x) and len(finer):
            half = 0.5 * np.asarray(dx, dtype=float) / 2**ln
            # in units of half a cell: covered when within it in every direction
            d, _ = cKDTree(finer / half).query(x / half, p=np.inf, distance_upper_bound=1.0)
            keep = ~np.isfinite(d) | (d >= 1.0 - 1e-9)
            x, v = x[keep], v[keep]
        points.append(x)
        values.append(v)
        which.append(np.full(len(v), ln))
    if with_level:
        return np.concatenate(points), np.concatenate(values), np.concatenate(which)
    return np.concatenate(points), np.concatenate(values)


def finest(levels, dx, cells, interp="nearest"):
    """(the finest mesh's cell centres per direction, values on them (shape: their lengths)):
    the flat finest points interpolated there (nearest, or linear: nearest outside their hull).
    cells: level 0's per direction (a domain box's upper cell + 1)"""
    points, values = flat_finest(levels, dx)
    ratio = 2 ** (len(levels) - 1)
    fdx = np.asarray(dx, dtype=float) / ratio
    x = [(np.arange(n * ratio) + 0.5) * h for n, h in zip(np.ravel(cells), fdx)]
    if len(dx) == 1:
        order = np.argsort(points[:, 0])
        px, pv = points[order, 0], values[order]
        if interp == "linear":
            return x, np.interp(x[0], px, pv)
        idx = np.clip(np.searchsorted(px, x[0]), 1, len(px) - 1)
        idx -= (x[0] - px[idx - 1]) < (px[idx] - x[0])
        return x, pv[idx]
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    grid = np.stack(np.meshgrid(*x, indexing="ij"), axis=-1)
    nearest = NearestNDInterpolator(points, values)(grid)
    if interp == "nearest":
        return x, nearest
    linear = LinearNDInterpolator(points, values)(grid)
    return x, np.where(np.isfinite(linear), linear, nearest)


def slice_levels(levels, dx, axis, at):
    """levels cut at coordinate at along axis: per level its layer of points nearest at, within
    half of that level's cell (none where the level does not reach at), that direction dropped;
    (the cut levels, dx without axis)"""
    dx = np.asarray(dx, dtype=float)
    kept = [d for d in range(len(dx)) if d != axis]
    cut = []
    for ln, (points, values) in enumerate(levels):
        half = 0.5 * dx[axis] / 2**ln
        distance = np.abs(points[:, axis] - at) if len(points) else np.empty(0)
        near = distance <= half * (1 + 1e-9)
        if near.any():  # one layer: the nearest (a plane between two: the lower one)
            layer = points[near, axis][np.argmin(distance[near])]
            near &= np.isclose(points[:, axis], layer)
        cut.append((points[near][:, kept], values[near]))
    while len(cut) > 1 and not len(cut[-1][1]):
        cut.pop()  # finer levels that do not reach the plane
    return cut, dx[kept]


def finest_slice(levels, dx, cells, axis, at, interp="nearest"):
    """a plane of a field, at coordinate at along axis, on the finest mesh reaching it: the two
    other directions' cell centres and the values on them (finest of slice_levels). A 3D
    hierarchy's 2D picture; a 2D one's cut is a line"""
    cut, cut_dx = slice_levels(levels, dx, axis, at)
    kept = [d for d in range(len(np.ravel(cells))) if d != axis]
    return finest(cut, cut_dx, np.ravel(cells)[kept], interp)
