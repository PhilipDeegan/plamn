"""the 2D Harris of etc/exec/harris_2d.cpp, refined by tagging on B: J_z and the density on the
finest mesh at the end, the refined level's extent, and the reconnected flux over time (along the
lower sheet: plamn/finest_mesh.py's finest_slice)"""

import json
import subprocess

import numpy as np

from ._plotting import MAGNITUDE_MAP, SERIES, SIGNED_MAP, finest_mesh, plt, save

CASE = {
    "title": "Harris current sheets, hybrid 2D with refinement",
    "category": "hybrid",
    "summary": "Two current sheets, each perturbed at an X point, hybrid PIC (20 particles a "
    "cell), a second level tagged on B. Reconnection at the X points grows the flux between "
    "them.",
    "builds": ["exec_harris_2d"],
}

STEPS, EVERY = 2000, 100


def reconnected_flux(fm, dump, sheet_y):
    """max - min along the sheet of A_z = integral of B_y over x, on the finest mesh there"""
    levels, dx, cells, t = fm.levels_from_json(dump, "EM_B_y")
    (x,), by = fm.finest_slice(levels, dx, cells, axis=1, at=sheet_y)
    a = np.cumsum(by) * (x[1] - x[0])
    return t, a.max() - a.min()


def run(out, bin_dir):
    fm = finest_mesh()
    dumps = out / "dumps"
    subprocess.run([str(bin_dir / "exec_harris_2d/exec_harris_2d"), "--steps", str(STEPS),
                    "--levels", "2", "--pools", "2", "--dump", str(dumps), "--dump-every",
                    str(EVERY)], check=True)
    files = sorted(dumps.glob("*.json"), key=lambda p: int(p.stem))
    last = files[-1]

    maps = {}
    for name in ("EM_B_x", "EM_B_y", "protons_density"):
        levels, dx, cells, t = fm.levels_from_json(last, name)
        (x, y), maps[name] = fm.finest(levels, dx, cells)
    h = x[1] - x[0]
    jz = np.gradient(maps["EM_B_y"], h, axis=0) - np.gradient(maps["EM_B_x"], h, axis=1)
    dump = json.loads(last.read_text())
    fine_patches = dump["patches"][1:]
    fine_boxes = dump["fields"]["EM_B_y"][1:]
    extent = (0, x[-1] + h / 2, 0, y[-1] + h / 2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    limit = np.abs(jz).max()
    for ax, data, cmap, label, vmin in (
        (axes[0], jz, SIGNED_MAP, "J_z", -limit),
        (axes[1], maps["protons_density"], MAGNITUDE_MAP, "density", None),
    ):
        im = ax.imshow(data.T, origin="lower", extent=extent, cmap=cmap, vmin=vmin,
                       vmax=-vmin if vmin is not None else None)
        ax.grid(False)
        ax.set(xlabel="x (d_i)", ylabel="y (d_i)", title=f"{label}, t = {t:g}")
        fig.colorbar(im, ax=ax, shrink=0.8)
    for ln, patches in enumerate(fine_patches, start=1):
        for lower, upper in patches:
            lo, hi = np.asarray(lower) * dx / 2**ln, (np.asarray(upper) + 1) * dx / 2**ln
            axes[0].add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, linewidth=0.3,
                                            edgecolor="#191919"))
    maps_png = save(fig, out, "maps.png")

    Ly = cells[1] * dx[1]
    rows = [reconnected_flux(fm, f, 0.3 * Ly) for f in files]
    t_flux, flux = np.asarray(rows).T
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(t_flux, flux - flux[0], color=SERIES[0], marker="o", markersize=4)
    ax.set(xlabel="t (1/Omega_ci)", ylabel="reconnected flux (gain)",
           title="lower sheet: max - min of A_z along y = 0.3 L_y")
    flux_png = save(fig, out, "flux.png")

    fine_cells = sum(int(np.prod(np.asarray(u) - np.asarray(lo) + 1))
                     for lo, u in fine_boxes[0]["boxes"]) if fine_boxes else 0
    for f in files:  # the plots hold what is published: a dump is MBs
        f.unlink()
    dumps.rmdir()
    return {
        "plots": [(maps_png, "J_z (level 1's extent outlined) and the protons' density on the "
                   "finest mesh at the end."),
                  (flux_png, "The reconnected flux gained since the first dump.")],
        "metrics": {
            "flux_gain": {"value": float(flux[-1] - flux[0]), "unit": "B_0 d_i"},
            "level_1_points": {"value": fine_cells, "unit": ""},
            "t_end": {"value": float(t), "unit": "1/Omega_ci"},
        },
    }
