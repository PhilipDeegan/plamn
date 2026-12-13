"""a simulation's initial hierarchy made level by level, in the simulator's phases
(doc/simulator/initialization.md, doc/src/python3/hier.md): a Simulator set up but not
initialized, then each level in order, then finish_init

    simulator = ph.Simulator(sim).setup()
    hier.init_level(simulator, 0, [domain_box(sim)])
    hier.init_level(simulator, 1, boxes, source="coarser",
                    particles={"protons": lambda layout: pp.maxwellian(...)})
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
    if particles:
        patch_level = simulator.data_wrangler().getHybridPatchLevel(level)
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
