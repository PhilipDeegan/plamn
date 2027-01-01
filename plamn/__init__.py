"""plamn: run pyphare's python with plamn's C++

    import plamn
    plamn.patch()  # before using pyphare

patch() points pyphare at plamn:
  - pharein.initialize.dict_populator.dictator() returns the current simulation's
    plamn Dict, a python owned object, instead of the global pybindlibs.dictator module
  - pharein.clearDict() drops it, so the next simulation starts from an empty Dict
  - pyphare.cpp.cpp_etc_lib() returns plamn.etc
  - pyphare.cpp.cpp_lib(sim) returns plamn's simulator module for sim's permutation,
    built from the Dict (plamn.etc.make_hierarchy() hands it to make_simulator)
  - MPI started by pyphare's startMPI() (plamn_etc's MpiLifeCycle), no SAMRAI, no pybindlibs
    build checks
"""

import atexit

from . import etc

_dict = None


def current_dict():
    """the Dict pyphare is filling, made on first use"""
    global _dict  # noqa: PLW0603 (one Dict per process)
    if _dict is None:
        _dict = etc.Dict()
    return _dict


def clear_dict():
    """forget the current Dict, releasing the python functions it holds"""
    global _dict  # noqa: PLW0603 (one Dict per process)
    if _dict is not None:
        _dict.clear()
    _dict = None


def cpp_lib(sim):
    """the plamn simulator module of sim's build permutation, as pyphare.cpp.cpp_lib"""
    import importlib

    # plamn's own id, not pyphare.cpp.simulator_id: pyphare master's has no layout/allocator,
    # tiling_gpu's does. Without them in the simulation, plamn's defaults
    layout = getattr(sim, "model_layout", None) or "AoSMapped"
    allocator = getattr(sim, "allocator", None) or "CPU"
    if not getattr(sim, "interp_order", None) and getattr(sim, "mhd_timestepper", None):
        # MHD only: pyphare's MHD id (the scheme is a run time choice). No particles: the
        #  layout only picks the grids, untiled for all but the tile set layouts (pyphare branches
        #  differ in an MHD simulation's default: AoS, AoSMapped): plamn's AoS module. Hall is
        #  a run time choice too
        if "TS" not in layout:
            layout = "AoS"
        choices = (sim.reconstruction, sim.limiter, sim.riemann)
        sim_id = f"{sim.ndim}_{layout}_{allocator}_" + "_".join(choices)
        build = (
            f"./mkn.py --mhd --dim {sim.ndim} --layout {layout} --allocator {allocator}"
            f" --reconstruction {choices[0]} --limiter {choices[1]} --riemann {choices[2]}"
        )
    else:
        from plamn import particle_precision

        precision = particle_precision.of(getattr(sim, "particle_precision", None))
        precision.check_layout(layout)
        sim_id = (
            f"{sim.ndim}_{sim.interp_order}_{sim.refined_particle_nbr}_{layout}_{allocator}"
            f"{precision.suffix()}"
        )
        build = (
            f"./mkn.py --dim {sim.ndim} --interp {sim.interp_order}"
            f" --refined {sim.refined_particle_nbr} --layout {layout} --allocator {allocator}"
            f"{precision.flags()}"
        )
        if getattr(sim, "mhd_timestepper", None):
            # MHD levels under hybrid ones (AMR/max_mhd_level): the hybrid id, then MHD's
            choices = (sim.reconstruction, sim.limiter, sim.riemann)
            sim_id += "_" + "_".join(choices)
            build += (
                f" --coupled --reconstruction {choices[0]} --limiter {choices[1]}"
                f" --riemann {choices[2]}"
            )
    name = f"plamn.plamn_cpp_{sim_id}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(f"{name} is not built: {build}") from e


DRAWS = ("stream", "counter")


def _population_options(name, density_background=0.0, draws="stream"):
    """plamn's population options, checked before the population is registered"""
    if not density_background >= 0.0:
        raise ValueError(f"population {name}: density_background must be >= 0")
    if draws not in DRAWS:
        raise ValueError(f"population {name}: draws must be one of {DRAWS}, not {draws!r}")
    return {"density_background": float(density_background), "draws": draws}


def _patch_population_options():
    """a population's density_background (default 0): the constant part of its density, added
    to its density function (which then holds what varies, and must not take the density below
    the cut-off where the background is above it); a background at least the population's
    density_cut_off populates every cell, so counting its particles samples nothing. Its draws
    (default "stream"): how each cell's particles are drawn from its random stream, "stream" in
    order as the C++ standard library's distributions (libstdc++'s) draw them, "counter" each
    particle at its own place in the stream, any particle on its own (in parallel on a GPU).
    pyphare's add_population takes a fixed keyword list: take them here, write them next to
    density_cut_off"""
    from pyphare.pharein.initialize import hybrid
    from pyphare.pharein.maxwellian_fluid_model import MaxwellianFluidModel

    add_population = MaxwellianFluidModel.add_population

    def add_population_with_options(self, name, density_background=0.0, draws="stream", **kwargs):
        options = _population_options(name, density_background, draws)
        add_population(self, name, **kwargs)
        self.model_dict[name].update(options)

    MaxwellianFluidModel.add_population = add_population_with_options

    populate = hybrid._populate_populations

    def populate_with_options(dp, sim):
        populate(dp, sim)
        model = sim.model.model_dict
        for i, pop in enumerate(sim.model.populations):
            path = f"simulation/ions/pop{i:d}/particle_initializer"
            dp.add_double(f"{path}/density_background", model[pop].get("density_background", 0.0))
            dp.add_string(f"{path}/draws", model[pop].get("draws", "stream"))

    hybrid._populate_populations = populate_with_options


# each closure's options: any other one is refused, not left to its default
ELECTRON_CLOSURE_OPTIONS = {"isothermal": ("Te",), "polytropic": ("Pe",)}


def _electron_options(closure, options):
    """options, if each is one of closure's (ELECTRON_CLOSURE_OPTIONS): a misspelled one, e.g.
    te=0.5, would otherwise run with the default Te"""
    if closure not in ELECTRON_CLOSURE_OPTIONS:
        raise ValueError(
            f"ElectronModel: unknown closure {closure!r},"
            f" expected one of {tuple(ELECTRON_CLOSURE_OPTIONS)}"
        )
    allowed = ELECTRON_CLOSURE_OPTIONS[closure]
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(
            f"ElectronModel: {', '.join(map(repr, unknown))} not options of the {closure}"
            f" closure, which takes {', '.join(map(repr, allowed))}"
        )
    return options


def _patch_electron_closures():
    """ElectronModel(closure="polytropic", Pe=f): Pe = s n^gamma, the entropy s carried by the
    electron flow (#91); gamma is the Simulation's (also the MHD adiabatic index), not an option
    of the closure. The dictionary takes the initial entropy s = Pe / n^gamma of the analytic ion
    charge density (sum of the populations' charge * density), free of the deposit's noise.
    Either closure takes only its own options (ELECTRON_CLOSURE_OPTIONS)"""
    import numpy as np
    from pyphare.pharein import electron_model, global_vars
    from pyphare.pharein.initialize import hybrid

    class PolytropicClosure:
        closure_name = "polytropic"

        def __init__(self, **kwargs):
            if "Pe" not in kwargs:
                raise ValueError(
                    "ElectronModel: the polytropic closure needs the initial electron pressure 'Pe'"
                )
            for name in ("gamma", "Gamma"):
                if name in kwargs:
                    raise ValueError(
                        f"ElectronModel: '{name}' is not an option of the closure, the polytropic"
                        " index is the 'gamma' given to Simulation"
                    )
            self.Pe = kwargs["Pe"]

        @staticmethod
        def name():
            return PolytropicClosure.closure_name

        def dict_path(self):
            return {"name/": PolytropicClosure.closure_name}

    electron_model.PolytropicClosure = PolytropicClosure
    init = electron_model.ElectronModel.__init__

    def init_with_closures(self, closure=None, **options):
        if closure == "polytropic":
            self.closure = PolytropicClosure(**options)  # its gamma message first
            _electron_options(closure, options)
            global_vars.sim.set_electrons(self)
        else:
            init(self, closure=closure, **_electron_options(closure, options))

    electron_model.ElectronModel.__init__ = init_with_closures

    populate = hybrid._populate_electrons

    def populate_with_closures(dp, sim):
        closure = sim.electrons.closure
        if closure.name() != "polytropic":
            return populate(dp, sim)
        path = "simulation/electrons/pressure_closure/"
        gamma = float(getattr(sim, "gamma", 5.0 / 3.0))
        model, pops = sim.model.model_dict, sim.model.populations

        def entropy(*x):
            n = sum(model[pop]["charge"] * model[pop]["density"](*x) for pop in pops)
            if np.any(np.asarray(n) <= 0):
                raise ValueError("polytropic electrons: the ion charge density must be > 0")
            pe = closure.Pe(*x)
            return np.broadcast_to(pe / n**gamma, np.shape(x[0])).astype(np.float64)

        dp.add_string(path + "name", "polytropic")
        dp.add_double(path + "gamma", gamma)
        dp.add_init_function(sim.ndim, path + "Pe", closure.Pe)
        dp.add_init_function(sim.ndim, path + "s", entropy)

    hybrid._populate_electrons = populate_with_closures


def set_tag_boxes(sim, tag_boxes):
    """levels made at initialization from tag_boxes ({level: boxes}, levels from 1, each in its
    own level's cells: pyphare Boxes or (lower, upper) pairs, e.g. Tagger(sim).tag()) instead of
    from their coarser level's tags (refinement="tagging"); each must be nested in its coarser
    level (the simulator checks)"""
    if sim.refinement != "tagging":
        raise ValueError('tag boxes need refinement="tagging"')
    from plamn.amr import _box

    sim._plamn_tag_boxes = {
        int(ln): [_box(b) for b in boxes] for ln, boxes in tag_boxes.items() if int(ln) > 0
    }


# adaptive time_step keys plamn reads that pyphare's time_step check does not know (it rejects
#  unknown keys): taken out before it, written to the dict after it
_PLAMN_TIME_STEP_INTS = ("fine_level_substeps_max", "level0_dt_shrink_max")
_PLAMN_TIME_STEP_DOUBLES = ("cfl_particles",)


def _patch_time_step_keys():
    """time_step=dict(mode="adaptive", cfl_wave=..., cfl_particles=..., ...): cfl_particles (the
    hybrid particle bound, core/numerics/stable_dt/particles.hpp; default 0.5, 0: off) and the run
    stops' limits fine_level_substeps_max / level0_dt_shrink_max (default 1000)"""
    from pyphare.pharein import timestepper

    resolve = getattr(
        timestepper._resolve_dict_time_step,
        "_plamn_original",
        timestepper._resolve_dict_time_step,
    )

    def resolve_dict_time_step(ts, **kwargs):
        extra = {
            k: ts[k] for k in _PLAMN_TIME_STEP_INTS + _PLAMN_TIME_STEP_DOUBLES if k in ts
        }
        stepper = resolve({k: v for k, v in ts.items() if k not in extra}, **kwargs)
        if extra and stepper.mode != "adaptive":
            raise ValueError(f"Error: {sorted(extra)} are adaptive time_step keys")
        for k in _PLAMN_TIME_STEP_INTS:
            if k in extra and (isinstance(extra[k], bool) or int(extra[k]) < 1):
                raise ValueError(f"Error: adaptive time_step '{k}' must be an int >= 1")
        if "cfl_particles" in extra and extra["cfl_particles"] < 0:
            raise ValueError("Error: adaptive time_step 'cfl_particles' must be >= 0")
        stepper._plamn_extra = extra
        return stepper

    resolve_dict_time_step._plamn_original = resolve
    timestepper._resolve_dict_time_step = resolve_dict_time_step

    Adaptive = timestepper.AdaptiveTimeStepper
    populate = getattr(Adaptive.populate_dict, "_plamn_original", Adaptive.populate_dict)

    def populate_dict(self, dp):
        populate(self, dp)
        for k, v in (getattr(self, "_plamn_extra", None) or {}).items():
            if k in _PLAMN_TIME_STEP_INTS:
                dp.add_int(f"simulation/time_step/{k}", int(v))
            else:
                dp.add_double(f"simulation/time_step/{k}", float(v))

    populate_dict._plamn_original = populate
    Adaptive.populate_dict = populate_dict


def _patch_populate_amr():
    from pyphare.pharein.initialize import general

    populate_amr = general.populate_amr

    def populate_amr_with_plamn(dp, sim):
        populate_amr(dp, sim)
        from plamn import knobs

        knobs.write(sim, dp)  # each knob's spec (a dict given: made into it), plamn/knobs.py
        dp.add_string("simulation/log", _log)  # the simulator's log_to_file: _patch_log
        _write_level_steps(sim, dp)
        for ln, boxes in sorted((getattr(sim, "_plamn_tag_boxes", None) or {}).items()):
            path = f"simulation/AMR/refinement/tagging/tag_boxes/L{ln}/"
            dp.add_int(path + "nbr_boxes", len(boxes))
            for i, (lower, upper) in enumerate(boxes):
                for d, k in enumerate("xyz"[: len(lower)]):
                    dp.add_int(path + f"B{i}/lower/{k}", lower[d])
                    dp.add_int(path + f"B{i}/upper/{k}", upper[d])

    general.populate_amr = populate_amr_with_plamn


def _write_level_steps(sim, dp):
    """the Simulation(time_ratio=..., init_sync=...) keywords, checked here: simulation/time_ratio
    (an int, 1 or above), simulation/init_sync (a bool); not given: not written, the defaults"""
    ratio = getattr(sim, "time_ratio", None)
    if ratio is not None:
        if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 1:
            raise ValueError(f"Simulation time_ratio: an int, 1 or above, not {ratio!r}")
        dp.add_int("simulation/time_ratio", ratio)
    sync = getattr(sim, "init_sync", None)
    if sync is not None:
        if not isinstance(sync, bool):
            raise ValueError(f"Simulation init_sync: a bool, not {sync!r}")
        dp.add_bool("simulation/init_sync", sync)


def _patch_layout_for():
    """pharesee's hierarchy_from_sim builds layouts with fixed ghost widths (hybrid: field 2, 4,
    4 and particles 1, 2, 2 for interp 1, 2, 3, in HybridGridLayoutFor; MHD: a table per
    reconstruction, pyphare's own version's): use the width each patch data carries (nGhosts:
    hybrid from plamn's allowed particle cell jump, MHD from the reconstruction) instead. Both
    signatures: with a model argument (wrangler) and without (master, MHD by the qty's name)."""
    try:  # pharesee needs matplotlib, not every plamn user has it
        from pyphare.pharesee.hierarchy import fromsim
    except ImportError:
        return
    from pyphare.core import gridlayout
    from pyphare.core.box import Box

    original = getattr(
        fromsim.make_layout_for, "_plamn_original", fromsim.make_layout_for
    )

    def make_layout_for(simulator, patch_data, qty, dl, *model):
        box = Box(patch_data.lower, patch_data.upper)
        if (model and model[0] == "MHD") or str(qty).startswith("mhd"):
            return gridlayout.MHDGridLayoutFor(
                box,
                patch_data.origin,
                dl,
                simulator.simulation.reconstruction,
                ghosts_nbr=[patch_data.nGhosts] * box.ndim,
            )
        return gridlayout.HybridGridLayoutFor(
            box,
            patch_data.origin,
            dl,
            simulator.interp_order(),
            ghosts_nbr=[patch_data.nGhosts] * box.ndim,
            is_particle_layout=(qty == "particles"),
        )

    make_layout_for._plamn_original = original
    fromsim.make_layout_for = make_layout_for


def _finalize_mpi():
    from pyphare.simulator import simulator

    life_cycle = simulator.life_cycles.pop("samrai", None)
    if life_cycle is not None:
        life_cycle.finalize()


_patched = False


def _patch_enum_int():
    """pyphare's DictPopulator.add_enum_int, its enum member names matched without case: pyphare
    branches differ (tiling_gpu: as given, "TVDRK2"; wrangler: lower cased, "tvdrk2"), plamn.etc's
    enums are named as the C++ (TVDRK2, VanLeer, AoSMapped)"""
    from pyphare.pharein.initialize.dict_populator import DictPopulator

    def add_enum_int(self, path, enum_name, member_name):
        enum_cls = getattr(etc, enum_name)
        members = {name.lower(): member for name, member in enum_cls.__members__.items()}
        member = members.get(str(member_name).lower())
        if member is None:
            raise ValueError(
                f"{enum_name}: unknown value '{member_name}',"
                f" expected one of {list(enum_cls.__members__)}"
            )
        self.add_int(path, int(member.value))

    DictPopulator.add_enum_int = add_enum_int


# where the simulator's std::cout goes, simulation/log (input/log.hpp): pyphare's
#  Simulator(log_to_file=True), the default, a file per rank, else cli. Written in the dict, no
#  environment variable: pyphare's _log_to_file sets PHARE_LOG
_log = "cli"


def _patch_log():
    from pyphare.simulator import simulator

    if getattr(simulator.Simulator.setup, "_plamn", False):
        return
    setup = simulator.Simulator.setup

    def setup_with_log(self):
        global _log  # noqa: PLW0603
        _log = "rank_files" if self.log_to_file else "cli"
        try:
            return setup(self)
        finally:
            _log = "cli"

    def log_to_file(self):  # the directory only: every rank's file in it, rank 0 makes it
        from pathlib import Path

        from pyphare import cpp

        if cpp.mpi_rank() == 0:
            Path(".log").mkdir(exist_ok=True)
        cpp.mpi_barrier()

    setup_with_log._plamn = True
    simulator.Simulator.setup = setup_with_log
    simulator.Simulator._log_to_file = log_to_file


def _patch_live_simulators():
    """plamn's simulators hold no process wide state (no SAMRAI statics): several may be
    live side by side (the restart tests run one from another's restart, both advanced). A
    pyphare that allows one live simulator per process (wrangler: _replace_live_simulator raises
    while the previous one has not reached its final time, else resets it) keeps its record of
    the last one set up, nothing else"""
    import weakref

    from pyphare.simulator import simulator

    if not hasattr(simulator.Simulator, "_replace_live_simulator"):
        return

    def replace_live_simulator(self):
        from pyphare.simulator import _simulator

        _simulator.obj = weakref.ref(self)

    simulator.Simulator._replace_live_simulator = replace_live_simulator


# plamn's Simulation keywords that pyphare master does not know: the module's particle
#  layout, allocator and particle precision (cpp_lib reads them; default AoSMapped, CPU, doubles),
#  and the knobs (plamn/knobs.py)
PLAMN_KEYWORDS = (
    "model_layout",
    "allocator",
    "particle_precision",
    "time_ratio",  # a finer level's steps per coarser step (None: the refinement ratio squared)
    "init_sync",  # False: each level's own moments until the first synchronization (PHARE's)
)


def _patch_keywords():
    from pyphare.pharein import simulation

    if getattr(simulation.check_optional_keywords, "_plamn", False):
        return
    original = simulation.check_optional_keywords

    def check_optional_keywords(**kwargs):
        extra = list(original(**kwargs))
        from plamn.knobs import KNOBS

        return extra + [k for k in (*PLAMN_KEYWORDS, *KNOBS) if k not in extra]

    check_optional_keywords._plamn = True
    simulation.check_optional_keywords = check_optional_keywords


def _patch_coupled_input():
    """MHD levels under hybrid ones (AMR/max_mhd_level, model_options MHD and hybrid): plamn's
    own input, no pyphare has coupling. One MHDModel holds the profiles and the ion species the
    hybrid levels carry, MHDModel(..., protons={charge, mass, nbr_part_per_cell, init,
    density_cut_off, draws}), with an ElectronModel. Each species' Maxwellian comes from the MHD
    state (one species for now): n = rho / m, V, vth = sqrt(max(P - Pe, 0) / (n m)) with the
    isothermal electrons' Pe = Te q n"""
    import numpy as np
    from pyphare.pharein import global_vars
    from pyphare.pharein.mhd_model import MHDModel

    init = MHDModel.__init__

    def init_with_species(self, density=None, vx=None, vy=None, vz=None, bx=None, by=None,
                          bz=None, p=None, **species):
        init(self, density, vx, vy, vz, bx, by, bz, p)
        self.populations = list(species)
        if len(self.populations) > 1:
            raise ValueError("plamn coupled input: one ion species for now")
        md = self.model_dict
        for name, d in species.items():
            mass, charge = float(d.get("mass", 1.0)), float(d.get("charge", 1.0))
            draws = _population_options(name, draws=d.get("draws", "stream"))["draws"]
            if name in md:
                raise ValueError(f"population {name}: already registered")

            def n(*x, mass=mass):
                return md["density"](*x) / mass

            def vth(*x, mass=mass, charge=charge):
                te = global_vars.sim.electrons.closure.Te
                ni = n(*x)
                ti = np.maximum(md["p"](*x) - te * charge * ni, 0.0) / ni
                return np.sqrt(ti / mass)

            md[name] = {
                "charge": charge,
                "mass": mass,
                "density": n,
                "vx": md["vx"],
                "vy": md["vy"],
                "vz": md["vz"],
                "vthx": vth,
                "vthy": vth,
                "vthz": vth,
                "nbrParticlesPerCell": int(d.get("nbr_part_per_cell", 100)),
                "init": dict(seed=d.get("init", {}).get("seed")),
                "density_cut_off": float(d.get("density_cut_off", 1e-16)),
                "draws": draws,
            }

    MHDModel.__init__ = init_with_species
    MHDModel.nbr_populations = lambda self: len(getattr(self, "populations", []))


def _patch_levels():
    """Simulation.add_level(level) (plamn.hier: a level of the initial hierarchy and how it is
    made), the Simulator initializing those levels through their own init"""
    from pyphare.pharein.simulation import Simulation
    from pyphare.simulator.simulator import Simulator

    if hasattr(Simulation, "add_level"):
        return

    def add_level(self, level):
        from plamn import hier

        return hier.add_level(self, level)

    Simulation.add_level = add_level
    original = Simulator.cpp_initialize

    def cpp_initialize(self):
        from pyphare.pharein.restarts import restart_time

        restarting = restart_time(self.simulation.restart_options or {}) is not None
        if self.initialized or restarting or not getattr(self.simulation, "plamn_levels", None):
            return original(self)  # a restart: every level from its file
        from plamn import hier

        self._check_setup()
        return hier.initialize(self)

    Simulator.cpp_initialize = cpp_initialize


def patch():
    """idempotent (nothing runs at import)"""
    global _patched  # noqa: PLW0603
    if _patched:
        return
    _patched = True

    import pyphare.pharein as ph
    from pyphare import cpp
    from pyphare.cpp import validate
    from pyphare.pharein.initialize import dict_populator

    dict_populator.dictator = current_dict
    ph.clearDict = clear_dict

    cpp.cpp_etc_lib = lambda: etc
    cpp.cpp_lib = cpp_lib

    _patch_keywords()
    _patch_layout_for()
    _patch_enum_int()
    _patch_live_simulators()
    _patch_log()
    _patch_population_options()
    _patch_electron_closures()
    _patch_populate_amr()
    _patch_time_step_keys()
    _patch_coupled_input()
    _patch_levels()

    # restart directories: 10 digits each side of the point, as the C++ restart_path_for_time
    #  (pyphare's 5 decimals cannot tell small steps apart); keep_last deletes by this name
    from pyphare.pharein import restarts

    restarts.format_time = lambda time: f"{time:021.10f}"

    validate.log_runtime_config = lambda *a, **k: None
    validate.check_build_config_is_runtime_compatible = lambda *a, **k: None

    # the Dict holds python functions: release them before the interpreter goes
    atexit.register(clear_dict)
    # MPI, if started (pyphare's startMPI): finalized before the interpreter goes
    atexit.register(_finalize_mpi)
