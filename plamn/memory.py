"""the simulator's memory as a tree (Simulator::memory's rows):

hier
  level0
    fields       N x per field             allocated
    particles
      domain     particles, used / allocated (the rest gaps and spare capacity)
scratch          every live damn allocation less the hierarchy's; none if they are less than
                 the hierarchy: its default spec memory (std::allocator) is not counted
measured         to check the counts by: the process's resident memory (managed memory
                 resident on the host included), a GPU's memory in use (every process's, the
                 context's too)
"""


def _size(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def rows(cpp_sim):
    """{path: (count, used bytes, allocated bytes)}"""
    return {
        path: (count, used, allocated)
        for path, count, used, allocated in cpp_sim.memory()
    }


def tree(cpp_sim):
    r = rows(cpp_sim)
    hier = {p: v for p, v in r.items() if p.startswith("hier/")}
    total = sum(v[2] for p, v in r.items() if p.startswith("allocated/"))
    in_hier = sum(v[2] for v in hier.values())
    lines = ["hier" + f"{_size(in_hier):>44}"]
    for level in sorted({p.split("/")[1] for p in hier}):
        lines += [f"  {level}"]
        if f := hier.get(f"hier/{level}/fields"):
            n, _, allocated = f
            each = _size(allocated / n) if n else "-"
            lines += [f"    fields  {n} x {each}".ljust(48) + f"{_size(allocated):>12}"]
        arrays = [
            (p.split("/")[-1], v)
            for p, v in hier.items()
            if p.startswith(f"hier/{level}/particles/")
        ]
        if arrays:
            lines += ["    particles"]
        for name, (n, used, allocated) in arrays:
            pct = f"{100 * used / allocated:.0f}% used" if allocated else ""
            lines += [f"      {name:<16}{n:>12,} particles".ljust(48)
                      + f"{_size(allocated):>12}  {_size(used)} {pct}"]  # fmt: skip
    if total >= in_hier:
        lines += ["scratch" + f"{_size(total - in_hier):>41}"]
    else:
        lines += [
            "scratch  unknown: the hierarchy's default spec memory is not counted"
        ]
    if total:
        lines += [f"  (live damn allocations {_size(total)}: "
                  + ", ".join(f"{p.split('/')[1]} {_size(v[2])}" for p, v in r.items()
                              if p.startswith("allocated/")) + ")"]  # fmt: skip
    measured = {p.split("/")[1]: v for p, v in r.items() if p.startswith("measured/")}
    if measured:
        lines += ["measured"]
    if rss := measured.get("rss"):
        lines += ["  process rss" + f"{_size(rss[2]):>36}"]
    if device := measured.get("device"):
        _, used, total = device
        lines += ["  device in use" + f"{_size(used):>34}" + f"  of {_size(total)}"]
    return "\n".join(lines)
