#!/usr/bin/env python3
# the tile_ring*.svg figures of ../tile_rings.md (SoAChunkedWinTS's tile rings), beside this
#  file or into the directory given: python3 tile_rings.py [dir]
import sys
from pathlib import Path

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

C = 16  # px a cell
CORE, RING1, RING2, GHOST, ACC, TEXT = "#4a7fc1", "#8fb3de", "#c9dbf1", "#d9d9d9", "#e8743b", "#222"
W_RING = 2  # the particle ghost width (interp 1 with a cell jump of 2, or interp 2/3)


def svg(w, h, body, defs=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
        f"{defs}"
        f'<rect width="{w}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def rect(x, y, w, h, fill="none", stroke="none", sw=1, extra=""):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}" {extra}/>'
    )


def text(x, y, s, anchor="start", size=12, weight="normal", fill=TEXT):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{s}</text>'
    )


ARROW = (
    f'<defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">'
    f'<path d="M0,0 L8,4 L0,8 z" fill="{ACC}"/></marker></defs>\n'
)


def layer(i, j, lo=0, hi=9):  # cells out from the tile [lo, hi]^2
    return max(lo - i, i - hi, lo - j, j - hi, 0)


# 1. a tile and its ring ---------------------------------------------------------------------
def figure_ring():
    lo, hi = -3, 23
    ox, oy = 30, 36

    def X(i):
        return ox + (i - lo) * C

    def Y(j):
        return oy + (hi - 1 - j) * C

    n = hi - lo
    b = [rect(X(lo), Y(hi - 1), n * C, n * C, fill="#f7f7f7")]
    for i in range(-W_RING, 10 + W_RING):
        for j in range(-W_RING, 10 + W_RING):
            k = layer(i, j)
            in_patch = 0 <= i < 20 and 0 <= j < 20
            fill = CORE if k == 0 else (GHOST if not in_patch else (RING1 if k == 1 else RING2))
            b.append(rect(X(i), Y(j), C, C, fill=fill))
    for k in range(n + 1):
        b.append(f'<line x1="{X(lo)}" y1="{oy + k*C}" x2="{X(hi)}" y2="{oy + k*C}" stroke="#ccc" stroke-width="0.5"/>')
        b.append(f'<line x1="{X(lo) + k*C}" y1="{oy}" x2="{X(lo) + k*C}" y2="{oy + n*C}" stroke="#ccc" stroke-width="0.5"/>')
    for (i0, j0) in [(0, 0), (10, 0), (0, 10), (10, 10)]:
        b.append(rect(X(i0), Y(j0 + 9), 10 * C, 10 * C, stroke="#333", sw=1.5, extra='stroke-dasharray="5,3"'))
    b.append(rect(X(0), Y(19), 20 * C, 20 * C, stroke="#000", sw=3))
    b.append(rect(X(-W_RING), Y(9 + W_RING), (10 + 2 * W_RING) * C, (10 + 2 * W_RING) * C, stroke=CORE, sw=2.5))
    for (i0, j0, name) in [(0, 0, "A"), (10, 0, "B"), (0, 10, "C"), (10, 10, "D")]:
        b.append(text(X(i0) + 5 * C, Y(j0 + 4) + 4, name, "middle", 20, "bold", "white" if name == "A" else "#555"))
    lx, ly = X(hi) + 25, oy + 6
    items = [
        (CORE, "none", "tile A's own cells (core_(t)): 10 x 10"),
        (RING1, "none", "its ring's first layer in the patch: most of its gaps"),
        (RING2, "none", "its ring's second layer: fewer gaps"),
        (GHOST, "none", "its ring outside the patch: the patch's ghost layer"),
        ("none", CORE, f"A's array (box()): its cells and its ring, {W_RING} wide"),
        ("none", "#000", "the patch box; tiles dashed"),
    ]
    for k, (f, s, label) in enumerate(items):
        y = ly + k * 24
        b.append(rect(lx, y, 16, 16, fill=f, stroke=s, sw=2.5))
        b.append(text(lx + 24, y + 12, label))
    y = ly + len(items) * 24 + 14
    for k, line in enumerate([
        "The ring is the particle ghost width: 1 at interp 1",
        "with a cell jump of 1, 2 at interp 2 and 3.",
        "A push moves a particle a cell jump at most:",
        "its crossers into B, C, D's cells stay in A's ring",
        "until the settle after the deposit.",
    ]):
        b.append(text(lx, y + k * 16, line))
    b.append(text(ox, 20, f"A tile's ring (2D: a patch of 2 x 2 tiles of 10 cells, particle ghost width {W_RING})", weight="bold"))
    return svg(X(hi) + 390, oy + n * C + 16, b)


# 2. a crosser through a step ---------------------------------------------------------------
def figure_step():
    cells = list(range(6, 14))
    W = 34
    ox, oy, ph = 110, 46, 116
    panels = [
        ("1. push + sync", "p moves from cell 9 to 10, B's: resettle_tile(A) keeps it in A's chunk of cell 10, in A's ring"),
        ("2. deposit", "A deposits p from its ring (sorted by cell); A's and B's graph boxes meet, the work graph orders them"),
        ("3. settle", "B takes A's chunk of cell 10 whole (take_from_rings), A's ring is emptied (clear_rings)"),
    ]
    b = []
    for k, (title, note) in enumerate(panels):
        y0 = oy + k * ph
        b.append(text(10, y0 - 10, title, weight="bold"))
        b.append(text(130, y0 - 10, note, size=11))
        for row, name in enumerate(["A's array", "B's array"]):
            y = y0 + row * (W + 14)
            b.append(text(ox - 10, y + W / 2 + 4, name, "end"))
            own = range(0, 10) if row == 0 else range(10, 20)
            lo, hi = (-W_RING, 9 + W_RING) if row == 0 else (10 - W_RING, 19 + W_RING)
            for c in cells:
                x = ox + (c - cells[0]) * W
                if c in own:
                    fill = CORE
                elif lo <= c <= hi:
                    fill = RING1 if abs(c - (9 if row == 0 else 10)) == 1 else RING2
                else:
                    fill = "white"
                b.append(rect(x, y, W, W, fill=fill, stroke="#666"))
            dots = [(9, 2, False)] if row == 0 else [(10, 2, False)]
            if row == 0 and k < 2:
                dots.append((10, 1, True))
            if row == 1 and k == 2:
                dots = [(10, 2, False), (10, 1, True)]
            for (c, cnt, hl) in dots:
                x = ox + (c - cells[0]) * W
                off = 22 if (hl and row == 1) else 0
                for d in range(cnt):
                    b.append(f'<circle cx="{x + 8 + off + d*10}" cy="{y + W/2}" r="4.5" fill="{ACC if hl else TEXT}"/>')
        xa = ox + (9 - cells[0]) * W + W / 2
        xp = ox + (10 - cells[0]) * W + 8
        if k == 0:
            b.append(f'<path d="M {xa} {y0 + 4} Q {(xa+xp)/2} {y0 - 6} {xp} {y0 + W/2 - 6}" fill="none" stroke="{ACC}" stroke-width="1.5" marker-end="url(#a)"/>')
        if k == 1:
            for dy in (W + 14 + 4, W + 14 + W - 4):
                b.append(f'<path d="M {xp} {y0 + W/2 + 6} L {xp + 4} {y0 + dy}" fill="none" stroke="{ACC}" stroke-width="1" stroke-dasharray="2,2"/>')
            b.append(text(ox + len(cells) * W + 12, y0 + W + 10, "its moments: the patch's", size=11, fill=ACC))
            b.append(text(ox + len(cells) * W + 12, y0 + W + 24, "fields, B's nodes too", size=11, fill=ACC))
        if k == 2:
            xb = ox + (10 - cells[0]) * W + 30
            b.append(f'<path d="M {xp} {y0 + W/2 + 6} L {xb} {y0 + W + 14 + W/2 - 7}" fill="none" stroke="{ACC}" stroke-width="1.5" marker-end="url(#a)"/>')
    for c in cells:
        b.append(text(ox + (c - cells[0]) * W + W / 2, oy + 3 * ph - 22, str(c), "middle", 11))
    b.append(text(ox + len(cells) * W / 2, oy + 3 * ph - 6, "x cell (A owns 0..9, B owns 10..19)", "middle", 11))
    lx = ox + len(cells) * W + 12
    for k, (f, label) in enumerate([(CORE, "the array's own cells"), (RING1, "its ring, first layer"), (RING2, "its ring, second layer")]):
        b.append(rect(lx, oy + k * 22, 16, 16, fill=f, stroke="#666"))
        b.append(text(lx + 22, oy + k * 22 + 12, label))
    return svg(lx + 250, oy + 3 * ph + 6, b, ARROW)


# 3. where the room is: A's array in memory ---------------------------------------------------
def figure_gaps():
    b = []
    ox, oy, H, unit = 20, 76, 30, 6
    x = ox
    target = None
    rows = [8, 9, 10, 11]
    for r in rows:
        x0 = x
        for y in range(-W_RING, 10 + W_RING):
            k = layer(r, y)
            if k == 0:
                edge = y in (0, 9) or r in (0, 9)
                n, gap = (3, 3) if edge else (3, 1)
                fill = CORE
            else:
                n, gap = 0, (3 if k == 1 else 1)
                fill = None
            if n:
                b.append(rect(x, oy, n * unit, H, fill=fill, stroke="#333"))
            else:
                b.append(f'<line x1="{x}" y1="{oy - 3}" x2="{x}" y2="{oy + H + 3}" stroke="{RING1 if k == 1 else RING2}" stroke-width="3"/>')
            if r == 10 and y == 5:
                target = x + 3
            b.append(rect(x + n * unit + (2 if not n else 0), oy, gap * unit, H, fill="white", stroke="#333", extra='stroke-dasharray="3,2"'))
            x += n * unit + gap * unit + (2 if not n else 0)
        label = f"x = {r}" + (" (A's)" if r < 10 else f" (ring, layer {r - 9})")
        b.append(f'<line x1="{x0}" y1="{oy + H + 10}" x2="{x - 2}" y2="{oy + H + 10}" stroke="#555"/>')
        b.append(text((x0 + x) / 2, oy + H + 26, label, "middle", 11))
        x += 14
    b.append(f'<path d="M {target} {oy - 24} L {target} {oy - 4}" stroke="{ACC}" stroke-width="2" marker-end="url(#a)"/>')
    b.append(text(target, oy - 44, "a crosser from (9, 5) into (10, 5): its empty chunk opens at its own", "middle", 11, fill=ACC))
    b.append(text(target, oy - 30, "slot from the last sort, the gap after it its room: no sort", "middle", 11, fill=ACC))
    y = oy + H + 46
    for k, (f, st, label) in enumerate([
        (CORE, "#333", "a chunk: a cell's particles, in cell order (2D: y fastest), a row of x after another"),
        ("white", "#333", "a gap: room for arrivals, laid out by sort() (set_slack): the tile's edge cells and"),
        (None, None, "    its ring's first layer weighted most, its second fewer, inner cells 1, none further"),
    ]):
        if f:
            b.append(rect(ox, y + k * 22, 16, 16, fill=f, stroke=st, extra='stroke-dasharray="3,2"' if f == "white" else ""))
        b.append(text(ox + 24, y + k * 22 + 12, label))
    b.append(text(ox, 20, "Tile A's array in memory: the rows x = 8 .. 11 (cells y -2 .. 11 a row)", weight="bold"))
    return svg(max(x + 40, 820), y + 3 * 22 + 8, b, ARROW)


(out / "tile_ring.svg").write_text(figure_ring())
(out / "tile_ring_step.svg").write_text(figure_step())
(out / "tile_ring_gaps.svg").write_text(figure_gaps())
