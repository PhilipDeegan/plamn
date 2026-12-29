# Level sets

`inc/plamn/models/level_sets.hpp`, a model's declarations (`inc/plamn/models/hybrid/sets.hpp`):
a model's scalar fields in sets. Each set is one allocation per level (`LevelArena`): a region per
field, every region of the level's capacity. A model with particles has the level's particle
arrays there too, slot for slot (`doc/core/data/particles/level_particles.md`): a
`LevelParticles` per species, each of its own type (`LevelSets<opts, Scalar, Particles...>`:
none for MHD, the ions for hybrid, the ions and electrons for the fully kinetic model).
`particles<S>()` is species S's, `for_each_species(fn)` walks them; laying out, freeing, placing
and taking a slot does every species'.

Every region is laid out as its centering's layout (primal or dual per direction: 2^dim of
them), the same in every field of that centering whatever its set or quantity. What a patch is in
a layout is `LevelSetsResolver`'s, per case; `LevelSets` uses only its names (`SpanLayout`,
`Spans`, a patch's `Leaves`):

| fields   | layout                              | a patch                                  |
|----------|-------------------------------------|------------------------------------------|
| untiled  | `mkn::kul::NestedSpanLayout<1>`     | a span: an offset and a size             |
| tiled    | `mkn::kul::NestedSpanLayout<2>`     | a node, its tiles the leaves             |

A leaf is a tile's values (untiled: the patch's), its alloc shape (ghosts, the primal directions'
extra node, `tile_shape`), each leaf aligned. A field's values are a `NestedSpanSet` over its
region (`LevelSets::spans(name)`): `.at(node)` the patch (tiled: `.at(node, t)` its tile t),
`node(slot, centering)` a patch's node. A patch's views can then be made from its
slot alone, and a regrid that moves a patch changes its centerings' layouts, not anything per
field. Fields of one centering hold their patches at the same places: a level wide operation
over them walks their regions together.

A layout's nodes are in memory order, free space between patches a node of its own: a
freed patch's node becomes free space (merged with its neighbours'), a placed patch takes the
first free node it fits, what it leaves free space up to the next node, so no other patch moves.

## What a regrid does

A level stays in one allocation per set. A patch has a slot there (its `Binding`'s index), a node
in each centering's layout, the space between them free. On regrid, per rank:

1. the kept patches stay where they are (their slices the regrid's sources, as the dropped
   patches' are while it reads them)
2. the new patches are placed in the free space, first fit per centering (`LevelSets::place`): holes
   left by earlier regrids, then the region's tail; if they do not all fit, they are made in sets
   of their own (`solver::regrid_make`). With clusters (all, blocks) a level has sets per
   cluster (`damn::core::storage_key`), and this is per cluster: a new patch goes into its cluster's
   sets, a new cluster's patches into sets of their own, which it keeps
3. after the regrid (`PatchStorage::settle`, from `hierarchy::regrid`): the dropped patches' slots
   freed, their space free for the next regrid; the patches made apart taken in (per sets)
   (`LevelSets::take`), every value and their particle arrays with them: into the free space if
   they fit, else the level packed (the layouts packed per centering, values moved with damn's
   `SpanMoves`, the memory grown if need be). The level is in one allocation per set again, and
   every patch is bound where its slices now are (`bind()`: its storage and views, the
   electrons' copies of the ions and J views too)

Per set, what the regrid does with the values:

| `OnRegrid` | What |
|---|---|
| `move` | the values go to the new patches: a field at a time, through a temporary (the field's whole level copied out, then written to the new patches' slices, sent to other ranks' patches, refined where nothing was) |
| `remap` | the layout alone: the values are set again before anything reads them |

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

`LevelSets` (`inc/plamn/models/level_sets.hpp`) is a level's sets: an arena per set, laid out
together on the level's local patches, a field found by its name. A patch, hybrid or MHD, is
made with a `Binding` (its level's sets, its place there, `models/patch_storage.hpp`): each of
its fields is over its slice (`Storage_t`: a `Field` view, or a `GridTileSet` over it when
tiled), named as the core view it backs. A level allocated whole (`solver::allocate`:
initialization, restarts) is one allocation per set, its patches at slots 0, 1, ... in order; a
regrid keeps it in that allocation (What a regrid does). A patch made without a binding (a prototype)
has sets of its own; the sets live while a patch bound to them does (a `shared_ptr` in its
binding).

A tiled level's tiles and how each sits in its slice: `LevelTileSet`, its padding per tile in
[tile_padding.md](tile_padding.md).
