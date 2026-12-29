"""a simulation's initial hierarchy made level by level, in the simulator's phases
(doc/simulator/initialization.md, doc/src/python3/hier.md)

Levels declared on the simulation, each initializing itself when the Simulator does:

    sim.add_level(hier.HybridLevel())  # level 0: the domain, the input's Maxwellian
    sim.add_level(hier.HybridLevel(boxes, initialize="maxwell", protons={...}))
    ph.Simulator(sim).run()

or the phases run by hand, on a Simulator set up but not initialized:

    simulator = ph.Simulator(sim).setup()
    hier.init_level(simulator, 0, [domain_box(sim)])
    hier.init_level(simulator, 1, boxes, particles={"protons": lambda layout: ...})
    hier.finish_init(simulator)
"""


def domain_box(sim):
    """the simulation's level 0 box: (lower, upper)"""
    return ([0] * sim.ndim, [n - 1 for n in sim.cells])


def init_level(simulator, level, boxes, source=None, fields=None, particles=None):
    """level made over boxes ((lower, upper) each), its fields and particles from source
    ("functions": the input's; "coarser": the level under it; default: functions on level 0,
    coarser above), fields overriding it for the fields. particles: {population: fn(layout) ->
    array} replacing those populations' domain particles patch by patch (an array made on the
    patch's layout: plamn.particles) before the moments"""
    cpp, InitFrom = simulator.cpp_sim, simulator.cpp_lib.InitFrom
    source = source or ("functions" if level == 0 else "coarser")
    cpp.make_level(level, [(list(lo), list(up)) for lo, up in boxes])
    cpp.init_fields(level, getattr(InitFrom, fields or source))
    cpp.init_particles(level, getattr(InitFrom, source))
    if particles:  # a wrangler of now (pyphare's caches its levels' models when made)
        patch_level = simulator.cpp_lib.DataWrangler(
            simulator.cpp_sim, simulator.cpp_hier
        ).getHybridPatchLevel(level)
        layouts = patch_level.getLayouts()
        for pop, make in particles.items():
            patch_level.setParticles(pop, {pid: make(layout) for pid, layout in layouts.items()})
    cpp.init_moments(level)
    return simulator


def finish_init(simulator):
    """after the last level: the simulator initialized, its first diagnostics dumped"""
    simulator.cpp_sim.finish_init()
    simulator.initialized = True
    simulator.dump()
    return simulator


class HybridLevel:
    """a hybrid level of a simulation's initial hierarchy (Simulation.add_level, in order from
    level 0): its boxes, in the coarser level's cells as refinement_boxes (level 0: the domain,
    none), and how its particles are made, initialize:

    - "maxwell": each population's Maxwellian load, its declaration this level's own where given
      (population=dict(...), as MaxwellianFluidModel's), else the input's. Level 0's default
    - "refine": split from the coarser level's. A finer level's default
    - fn(layout, population) -> array (plamn.particles): any particles, patch by patch

    The fields: level 0's from the input's functions, a finer level's refined from the coarser"""

    def __init__(self, boxes=None, initialize=None, **populations):
        if populations and initialize not in (None, "maxwell"):
            raise ValueError("HybridLevel: populations declared for a maxwell level only")
        if not (initialize in (None, "maxwell", "refine") or callable(initialize)):
            raise ValueError(f"HybridLevel: no initialize {initialize!r}")
        self.boxes = boxes
        self.initialize = initialize or ("maxwell" if populations else None)
        self.populations = populations

    def init(self, simulator, level):
        """this level's phases, the levels under it initialized"""
        from plamn import particles as pp

        sim = simulator.simulation
        initialize = self.initialize or ("maxwell" if level == 0 else "refine")
        if level == 0:
            boxes = [domain_box(sim)]
        else:
            r = sim.refinement_ratio
            boxes = [([r * v for v in lo], [r * (v + 1) - 1 for v in up]) for lo, up in self.boxes]
        if initialize == "refine" and level == 0:
            raise ValueError("HybridLevel: level 0 has no coarser level to refine")
        source = "functions" if initialize == "maxwell" and level == 0 else None
        unknown = set(self.populations) - set(sim.model.populations)
        if unknown:
            raise ValueError(f"HybridLevel: populations not in the model: {sorted(unknown)}")
        made = None
        if callable(initialize):
            made, names = initialize, list(sim.model.populations)
        elif initialize == "maxwell":
            # every population: this level's declaration, else the input's (level 0: loaded from
            #  the input's functions already)
            entries = (
                {} if level == 0 else
                {name: sim.model.model_dict[name] for name in sim.model.populations}
            )
            entries.update({
                name: pp.population(sim.ndim, name, **declaration)
                for name, declaration in self.populations.items()
            })

            def made(layout, name):
                return pp.maxwellian(simulator.cpp_lib, layout, name, entries[name])

            names = list(entries)
        particles = None
        if made and names:
            particles = {name: (lambda layout, name=name: made(layout, name)) for name in names}
        return init_level(simulator, level, boxes, source=source, particles=particles)


def add_level(sim, level):
    """the simulation's next level (Simulation.add_level): its boxes its refinement_boxes"""
    from pyphare.core.box import Box

    levels = sim.__dict__.setdefault("plamn_levels", [])
    ln = len(levels)
    if ln == 0:
        if level.boxes is not None:
            raise ValueError("add_level: level 0 is the domain (no boxes)")
        if sim.refinement_boxes:
            raise ValueError("add_level: levels added or refinement_boxes, not both")
        if sim.refinement != "boxes":
            raise ValueError('add_level: refinement="boxes" only (tagging: not yet)')
    else:
        if not level.boxes:
            raise ValueError(f"add_level: level {ln}'s boxes (in level {ln - 1}'s cells)")
        boxes = dict(sim.refinement_boxes or {})
        boxes[f"L{ln - 1}"] = [Box(list(lo), list(up)) for lo, up in level.boxes]
        sim.refinement_boxes = boxes
    sim.max_nbr_levels = max(sim.max_nbr_levels, ln + 1)
    levels.append(level)
    return sim


def initialize(simulator):
    """the simulation's added levels, each its init, then finish_init (no diagnostics: the
    Simulator's initialize writes them). From level 0 again after a failed attempt"""
    simulator.cpp_sim.reset_init()
    for ln, level in enumerate(simulator.simulation.plamn_levels):
        level.init(simulator, ln)
    simulator.cpp_sim.finish_init()
    simulator.initialized = True
    return simulator
