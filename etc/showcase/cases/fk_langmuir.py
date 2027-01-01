"""the 1D fully kinetic Langmuir oscillation (etc/exec/fk_1d.cpp): its E_x mode over time and
its spectrum, the measured frequency against the leapfrog's Bohm-Gross one"""

import json
import subprocess

import numpy as np

from ._plotting import SERIES, plt, save

CASE = {
    "title": "Langmuir oscillation, fully kinetic 1D",
    "category": "fully kinetic",
    "summary": "Protons and electrons (mass ratio 25, c/V_A 10), the electrons' bulk velocity "
    "rippled: the E_x mode oscillates at the plasma frequency with the thermal (Bohm-Gross) "
    "correction, as the leapfrog integrates it.",
    "builds": ["exec_fk_1d"],
}


def run(out, bin_dir):
    series = out / "series.json"
    subprocess.run([str(bin_dir / "exec_fk_1d/exec_fk_1d"), "--pools", "2", "--series",
                    str(series)], check=True)
    s = json.loads(series.read_text())
    sin, cos = np.asarray(s["sin"]), np.asarray(s["cos"])
    t = (np.arange(len(sin)) + 1) * s["dt"]
    omega, expected = s["omega"], s["expected"]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(t, sin, color=SERIES[0], label="sin(kx) part")
    ax.plot(t, cos, color=SERIES[1], label="cos(kx) part")
    ax.set(xlabel="t (1/Omega_ci)", ylabel="E_x mode")
    ax.set_title("E_x mode, k = 2 pi / L_x", pad=26)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    mode = save(fig, out, "mode.png")

    part = sin if np.abs(sin).max() > np.abs(cos).max() else cos
    n = 8 * len(part)  # zero padded: a finer frequency grid
    power = np.abs(np.fft.rfft(part - part.mean(), n)) ** 2
    w = 2 * np.pi * np.fft.rfftfreq(n, s["dt"])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(w, power / power.max(), color=SERIES[0])
    ax.axvline(expected, color="#666666", linestyle="--", linewidth=1)
    ax.annotate(f"expected {expected:.2f}", (expected, 0.9), xytext=(6, 0),
                textcoords="offset points", color="#191919")
    ax.set(xlim=(0, 3 * expected), xlabel="omega (Omega_ci)", ylabel="power (normalised)",
           title=f"spectrum: measured {omega:.2f} from the zero crossings")
    spectrum = save(fig, out, "spectrum.png")

    return {
        "plots": [(mode, "The E_x mode's projections, a step each."),
                  (spectrum, "Its power spectrum; the dashed line is the expected frequency.")],
        "metrics": {
            "omega": {"value": omega, "expected": expected, "rtol": 0.03, "unit": "Omega_ci"},
            "steps": {"value": len(sin), "unit": ""},
        },
    }
