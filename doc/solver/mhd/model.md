# The MHD model

`inc/plamn/solver/mhd/model.hpp` holds the MHD model of a simulation: its patch data per level
number, for the levels it is active on, and what its levels' advance needs that is not the
levels' data. It is an empty specialization when the build does not enable MHD.

## From the input

`MHDModel::from(sim)` builds it from the input's DAOs ([input.md](../../input.md)): `sim.mhd`
(`input::Mhd`, checked, its `fv_method` the build's) and `sim.boundaries` (checked against the
grid):

| Member | Input | Default |
|---|---|---|
| `gamma`, the heat capacity ratio | `mhd.gamma` (pyphare's `algo/fv_method/heat_capacity_ratio`) | 5/3 |
| `resistivity` | `mhd.resistivity` | 0 |
| `hyper_resistivity`, `hyper_mode` | `mhd.hyper_resistivity`, `hyper_mode` | 0, constant |
| `hall` | `mhd.hall` | false |
| `scheme`, the time integration | `mhd.time_integrator` (`algo/time_integrator_type`): Euler, TVDRK2, TVDRK3, SSPRK4_5 | required |
| `boundaries`, the physical boundaries' conditions | `sim.boundaries` (`grid/domain_boundaries`) | none |

- The time integration scheme and Hall are run time choices; the reconstruction (and its slope
  limiter) and the Riemann solver are the simulation's compile time options.
- Hyper resistivity is only allowed alongside the Hall term.
