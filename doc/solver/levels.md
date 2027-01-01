# Making a level's patch data

`solver/levels.hpp`: the model owning a level makes its patches, over the boxes the hierarchy's
`boxes` hold for it (damn's `damn::amr::cartesian::Shape`: doc/hierarchy/hierarchy.md).

`LevelMaker` is what making them reads: the hierarchy, its `Shape`, the models, the input's
`simulation`, and what a level's sets hold besides the model's own: the coupling's sync and reflux
sets on a hybrid level over an MHD level (`over_mhd`), the external field on an MHD level. The
Simulator makes one per use (`maker_`).

| Function | What |
|---|---|
| `allocate` | level ln's patch data on its local patches, one allocation per set (doc/models/level_sets.md), then linked |
| `link` | level ln's links (neighbours, the map to its coarser level, its level ghost cells): the model's `Reach`, as far as its resources reach, to `damn::amr::cartesian::link` |
| `make_sets` | the model's sets laid out on a level's layouts |
| `make_patch` | a patch over a box: bound to its place in the level's sets, else with sets of its own |
| `regrid_make` | a regrid's patches (`damn::mpi::regrid_level`): the new ones in the level's free space, else in sets of their own |
| `resize_levels` | the levels from n on gone, with their data |
| `over_mhd`, `under_hybrid` | the levels at the MHD / hybrid boundary (fixed by `max_mhd_level`) |
