"""particles without a simulation: a simulator module's patch layout, its domain particle array and
the simulation's own Maxwellian load into it, from a population declared as a simulation's
MaxwellianFluidModel takes it (the same keys and defaults): doc/src/python3/particles.md

    import plamn, plamn.particles as pp
    from plamn import plamn_cpp_3_1_6_SoAChunked_CPU as cpp
    pop = pp.population(3, "protons", density=n, vbulkx=vx, nbr_part_per_cell=100,
                        init={"seed": 12})
    layout = pp.patch_layout(cpp, (0, 0, 0), (19, 19, 19), dx=(0.4, 0.4, 0.4))
    particles = pp.maxwellian(cpp, layout, "protons", pop)
    w, icell, delta, v = particles.components()  # as the data wrangler's arrays

A seeded load gives a simulation's initial particles in the layout's cells, whatever the patch
(the draws are keyed by seed, population, level and cell).
"""

from types import SimpleNamespace

from . import etc


def population(ndim, name, **declaration):
    """a population's entry, as MaxwellianFluidModel(name=declaration) makes it: its
    add_population (plamn's options included), no Simulation needed"""
    from pyphare.pharein.maxwellian_fluid_model import MaxwellianFluidModel

    from . import patch

    patch()  # plamn's population options (density_background, draws), its functions' wrapper
    model = SimpleNamespace(dim=ndim, model_dict={})
    model.defaulter = MaxwellianFluidModel.defaulter.__get__(model)
    MaxwellianFluidModel.add_population(model, name, **declaration)
    return model.model_dict[name]


def patch_layout(module, lower, upper, dx, level=0, domain_origin=None, level_lower=None):
    """the layout of the cells lower..upper (inclusive, the level's index space) of a level of
    cell widths dx, as a simulation's: its origin domain_origin + (lower - level_lower) dx"""
    ndim = len(lower)
    domain_origin = domain_origin or (0.0,) * ndim
    level_lower = level_lower or (0,) * ndim
    origin = [domain_origin[i] + (lower[i] - level_lower[i]) * dx[i] for i in range(ndim)]
    return module.PatchLayout(list(lower), list(upper), list(dx), origin, level)


def profiles(entry):
    """a population entry's profiles, its functions wrapped as a simulation's input wraps them"""
    from pyphare.pharein.initialize.dict_populator import fn_wrapper

    def three(key):
        return [fn_wrapper(entry[f"{key}{c}"]) for c in "xyz"]

    return etc.MaxwellianProfiles(fn_wrapper(entry["density"]), three("v"), three("vth"))


def spec(name, entry):
    """a population entry's load: as a simulation reads it from its input"""
    return etc.MaxwellianSpec(
        entry["nbrParticlesPerCell"],
        seed=entry["init"].get("seed"),
        density_cut_off=entry["density_cut_off"],
        density_background=entry.get("density_background", 0.0),
        population_name=name,
        draws=getattr(etc.MaxwellianDraws, entry.get("draws", "stream")),
    )


def maxwellian(module, layout, name, entry):
    """population name's particles in layout's cells, from its entry (population(), or a
    MaxwellianFluidModel's model_dict[name]): a new domain array of module's"""
    particles = module.make_particles(layout)
    module.MaxwellianInitializer(profiles(entry), spec(name, entry)).load(particles, layout)
    return particles


def from_arrays(module, layout, weight, icell, delta, v):
    """a new domain array of module's holding these particles (weight (n), icell (n, ndim), delta
    (n, ndim), v (n, 3)), all in layout's cells"""
    import numpy as np

    ndim = len(layout.lower)
    weight = np.ascontiguousarray(weight, dtype=np.float64).reshape(-1)
    n = len(weight)
    return module.particles_from_arrays(
        layout,
        weight,
        np.ascontiguousarray(icell, dtype=np.int32).reshape(n, ndim),
        np.ascontiguousarray(delta, dtype=np.float64).reshape(n, ndim),
        np.ascontiguousarray(v, dtype=np.float64).reshape(n, 3),
    )
