# Level sets

A model's scalar fields in sets, one allocation per set per level: damn's level sets
(`damn/amr/level_sets.hpp`, damn's `doc/amr/level_sets.md`: the layouts per centering, the free
space, what a regrid does). `inc/plamn/models/level_storage.hpp` makes them plamn's:

| alias | what |
|---|---|
| `level_sets_options<opts>` | the build's dimension, allocator, and whether its layout tiles the fields (`core::tiles_fields`) |
| `LevelSets<opts, Scalar, Particles...>` | the level's sets, a store per particle type (`core::LevelParticles<P>`, `doc/core/data/particles/level_particles.md`): hybrid's one, the ions' populations |
| `PatchStorage<opts, Types, Qty, Particles...>` | a patch's fields over its slices, its sets made with the stores |

A model's declarations: `inc/plamn/models/hybrid/sets.hpp`, `inc/plamn/models/mhd/sets.hpp`, the
external field's in `inc/plamn/models/external_field_set.hpp`.

On regrid, new patches that do not fit the free space are made in sets of their own
(`solver::regrid_make`), taken in after the regrid (`PatchStorage::settle`, from
`damn::mpi::regrid_level`) with their particle arrays. With clusters (all, blocks) a level has sets per
cluster (`damn::core::storage_key`): a new patch goes into its cluster's sets, a new cluster's
patches into sets of their own, which it keeps. A patch's `bind()` rebinds its storage and views,
the electrons' copies of the ions and J views too.

A `move` set's values go to the new patches a field at a time, through a temporary (the field's
whole level copied out, then written to the new patches' slices, sent to other ranks' patches,
refined where nothing was).

## Hybrid

| Set | Fields | On regrid | Why |
|---|---|---|---|
| `em` | `EM_B`, `EM_E` | move | the state a step starts from |
| `em_step` | `EMPred_*`, `EMAvg_*`, `J`, `EM_B_old`, `EM_E_old` | remap | a step's own; the old ones by `prepare_step`, which a regrid calls |
| `flux_sum` | `EM_fluxSum_E` | move | summed over a coarser step's substeps for the reflux: moved until a regrid is shown to never fall within one |
| `ion_moments` | `ions_charge_density`, `ions_mass_density`, `ions_bulk_velocity`, `ions_charge_flux` | remap | deposited and coarsened again after a regrid (`rebuild_moments_`) |
| `pop_<name>` | `<name>_density`, `<name>_charge_density`, `<name>_flux` | remap | deposited again from the population's particles (`refined_moments`) |
| `electrons` | `Ve` | remap | from the ions and J each step |
| `Pe` | `Pe` | move when the closure's next step reads it first (`electron_restart_names`: polytropic), else remap | |
| `hybrid_coupling` | `mhd_rho`, `mhd_V_x`, `mhd_V_y`, `mhd_V_z`, `mhd_P`: a coarser MHD level's primitives | remap | the hybrid level over an MHD level only (`over_mhd_`): refined each coarser step before the spawns read them |
| `electron_closure` | the closure's own fields (`electron_fields`, polytropic: `Se_old`, `Se`, `Se_tmp`) | remap | from `Pe` each step; no set for a closure without fields |
| `external_field` | `EM_B0`, `EM_dB0dt` when time dependent | remap | the input's external field, set again after a regrid (`set_external_field_`); no set without one |

Not sets yet, grids of each patch's: the computed quantities' scratch (made on first use), the
untiled temporaries.

A level's patch quantities are those every level of its model has, and those it has for a
neighbouring level of another model (`hybrid_coupling`, MHD's `mhd_coupling`): a set only those
levels' sets have, the patch's views over it made when its sets have it.

A tiled field's slice holds its tiles one after another (`GridTileSet::values`): a tile's ghosts
overlap its neighbours', so a tiled patch's slice is larger than an untiled one's, and the size
per patch depends on its tiling (`LevelSets::layout`'s values, the patch type's
`slice_values`).

## MHD

`inc/plamn/models/mhd/sets.hpp`: what a regrid moves as the patch's resources do
(`models/mhd/resources.hpp`), a step's own remapped.

| Set | Fields | On regrid |
|---|---|---|
| `mhd_state_<s>` | state `s`'s `rho`, `rhoV`, `B`, `Etot`, `V`, `P` (`_s<s>` after `s > 0`) | move |
| `mhd_old` | `rho_old`, `rhoV_old`, `B_old`, `Etot_old`, `V_old`, `P_old` | move |
| `mhd_E` | `E`, `butcherE` | move |
| `mhd_butcher`, `mhd_flux_sum` | the butcher fluxes, the summed fluxes per face direction, `E_sum` | move |
| `mhd_fluxes`, `mhd_ct`, `mhd_non_ideal` | the last flux computation's fluxes and constrained transport inputs, `J`, `E_nonideal` | remap |
| `external_field` | `EM_B0`, `EM_dB0dt` when time dependent (no set without an external field) | remap |
| `mhd_coupling` | `E_old`, E at the step's start: the finest MHD level's only, a hybrid level over it (`under_hybrid`) | move |

A neighbouring model's set: see Hybrid's.

## A patch's fields

A patch, hybrid or MHD, is made with a `Binding` (its level's sets, its place there): each of its
fields is over its slice, named as the core view it backs. A level allocated whole
(`solver::allocate`: initialization, restarts) is one allocation per set, its patches at slots
0, 1, ... in order. A patch made without a binding (a prototype) has sets of its own.

A tiled level's tiles and how each sits in its slice: damn's `LevelTileSet`, its padding per tile
in [tile_padding.md](tile_padding.md).
