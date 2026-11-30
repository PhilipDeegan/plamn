# Level sets

`inc/plamn/models/level_sets.hpp`, a model's declarations (`inc/plamn/models/hybrid/sets.hpp`):
a model's scalar fields in sets. Each set is one allocation per level: for every field of the set
a region of the level's capacity for its centering, every local patch's slice of it in order.
The patches' fields are views into those regions.

## What a regrid does

From the old and the new level's boxes (per rank) each set is laid out on the new patches, grown
only when the new level does not fit its capacity. Then, per set:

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
| `electron_closure` | the closure's own fields (polytropic: `Se_old`, `Se`, `Se_tmp`) | remap | set within a step from Pe |

The computed quantities' scratch (made on first use) and the untiled temporaries are not sets
yet.
