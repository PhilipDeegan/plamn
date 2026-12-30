# Fully kinetic patch

`inc/plamn/models/fully_kinetic/patch.hpp`, its sets `inc/plamn/models/fully_kinetic/sets.hpp`.

A patch of a fully kinetic level: every species is particles, electrons included, and E comes
from Ampère–Maxwell ([ampere_maxwell.md](../../core/numerics/ampere_maxwell.md)), not Ohm's law.
Its fields are slices of the level's sets, as a hybrid patch's
([level_sets.md](../level_sets.md)).

## Species

`FKSpecies::of(populations)` splits the input's populations by the sign of their charge: above 0
the ions, below the electrons, each in the input's order. A charge of 0, a mass not above 0, no
electrons, or a population named `ions` or `electrons` (the species' totals' names) is refused. The model keeps the split (`FKModel::species`): a population holds its input
entry's address, so it outlives the patches.

Each species is a `FKPatch::Species<Particles, S>`, over its own particle type:

| species | `S` | particle type |
|---|---|---|
| `ions` | `ion_species` (0) | `IonParticles_t`, `SimOpts::species.ions` |
| `electrons` | `electron_species` (1) | `ElectronParticles_t`, `SimOpts::species.electrons` |

so electrons can be stored in a smaller encoding than ions. A species holds its populations and
totals as the movers and depositors take them (`core::Ions` over its particle type), the storage
under them, and its mover's boxing. Its arrays are `LevelSets::particles<S>()`'s.

## Sets

| set | fields | on regrid |
|---|---|---|
| `em` | `EM_B`, `EM_E`: B^n, E^{n-1/2} | move |
| `fk_step` | `EM_B_half` (B^{n+1/2}, the push's), `J` (J^n), `rho` (rho^{n-1/2}, the cleaning's) | remap |
| `ions_moments`, `electrons_moments` | `<species>_charge_density`, `_mass_density`, `_bulk_velocity`, `_charge_flux` | remap |
| `pop_<name>` | `<name>_density`, `<name>_charge_density`, `<name>_flux` | remap |
| `external_field` | B0, dB0/dt ([level_sets.md](../level_sets.md)) | remap |

## Views

`em` (B^n, E^{n-1/2}), `em_half` (B^{n+1/2} over `EM_B_half`, and E over `em`'s: E^{n+1/2} once
Ampère–Maxwell has advanced it), `J`, `rho`, and the external field when the input has one.
