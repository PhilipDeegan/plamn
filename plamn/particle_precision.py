"""how the ions' particles are stored and what they compute in, fixed when their module is built
(doc/core/data/particles/particle_spec.md): Simulation(particle_precision=ph.particle_precision(
...)) picks the module built with the same, ./mkn.py --delta ... --v ... --compute ...

    ph.Simulation(..., particle_precision=ph.particle_precision(delta="fixed4", v="float"))

A component's encoding: "double", "float", "fixed<1-6>" (delta only: [0, 1) in that many bytes)
or "trunc<2-8>" (a double's top bytes). compute: "fp64" ("fp32" from float storage is not built
yet). Anything but the defaults builds with the chunked SoA layouts only. Fully kinetic electrons
get their own later.

Nothing here imports plamn: mkn.py loads this file before any module is built."""

import re
from dataclasses import dataclass

# layouts a non-default precision builds with (Particles' static_assert)
LAYOUTS = ("SoAChunked", "SoAChunkedWinTS")
COMPUTES = ("fp64", "fp32")


def _component(name, encoding, fixed_allowed):
    """encoding as the C++ ComponentSpec (Encoding, bytes), checked as ComponentSpec's valid()"""
    if encoding == "double":
        return "Double", 8
    if encoding == "float":
        return "Float", 4
    m = re.fullmatch(r"(fixed|trunc)(\d)", str(encoding))
    if m:
        kind, n = m.group(1), int(m.group(2))
        if kind == "fixed" and fixed_allowed and 1 <= n <= 6:
            return "FixedPoint", n
        if kind == "trunc" and 2 <= n <= 8:
            return "Truncated", n
    fixed = "fixed<1-6>, " if fixed_allowed else ""
    raise ValueError(
        f"particle_precision {name}: double, float, {fixed}trunc<2-8>, not {encoding!r}"
    )


@dataclass(frozen=True)
class ParticlePrecision:
    delta: str = "double"
    v: str = "double"
    compute: str = "fp64"

    def __post_init__(self):
        _component("delta", self.delta, fixed_allowed=True)
        _component("v", self.v, fixed_allowed=False)
        if self.compute not in COMPUTES:
            raise ValueError(f"particle_precision compute: one of {COMPUTES}, not {self.compute!r}")
        if self.compute == "fp32":
            raise ValueError("particle_precision compute: fp64 only so far (fp32 is not built)")

    def is_default(self):
        return self == ParticlePrecision()

    def suffix(self):
        """the module name's: none for the defaults"""
        if self.is_default():
            return ""
        return f"_ions_d_{self.delta}_v_{self.v}_{self.compute}"

    def flags(self):
        """mkn.py's arguments building it"""
        if self.is_default():
            return ""
        return f" --delta {self.delta} --v {self.v} --compute {self.compute}"

    def check_layout(self, layout):
        if not self.is_default() and layout not in LAYOUTS:
            raise ValueError(
                f"particle_precision {self}: layouts {LAYOUTS} only, not {layout}"
            )

    def species(self):
        """SimOpts' species initializer, the C++ SpeciesSpecs: empty for the defaults"""
        if self.is_default():
            return ""

        def component(name, fixed_allowed):
            encoding, n = _component(name, getattr(self, name), fixed_allowed)
            return f"{{plamn::core::Encoding::{encoding}, {n}}}"

        return (
            "plamn::core::SpeciesSpecs{.ions = {"
            f".delta = {component('delta', True)}, .v = {component('v', False)}, "
            f".compute = plamn::core::ComputeReal::{self.compute}}}}}"
        )


def particle_precision(delta="double", v="double", compute="fp64"):
    """the ions' precision, checked here"""
    return ParticlePrecision(delta=delta, v=v, compute=compute)


def of(value):
    """a Simulation's particle_precision as a spec: None the defaults, a dict its arguments"""
    if value is None:
        return ParticlePrecision()
    if isinstance(value, ParticlePrecision):
        return value
    if isinstance(value, dict):
        return particle_precision(**value)
    raise ValueError(
        f"Simulation particle_precision: ph.particle_precision(...) or a dict, not {value!r}"
    )
