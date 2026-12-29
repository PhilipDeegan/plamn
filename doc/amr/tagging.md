# Tagging

`inc/plamn/amr/tagging.hpp` picks the cells of a level to refine from its fields.

1. A quantity (B, or one component of it) is read at cell centres (`cell_centred`): each primal
   direction is averaged over the cell's two nodes.
2. A criterion gives one indicator per cell, from the quantity's components around it.
3. A cell is tagged if any quantity's indicator is above that quantity's threshold.

## Criteria

A criterion has `indicator(components, cells, cell, dx)` and a `reach`: the cells it reads on
either side.

| Criterion | Indicator | Reach |
|---|---|---|
| `DefaultCriterion` (`"default"`), 1D | per component, `\|avg(c-1..c+3) - avg(c-2..c+2)\| / (1 + \|avg(c-2..c+2)\|)`; the L2 norm over the components | 3 |
| `DefaultCriterion`, 2D / 3D | the max over components and directions of `\|F(c+2e) - F(c)\| / (1 + \|F(c+e) - F(c)\|)` | 2 |
| `LohnerCriterion` | Lohner's estimator, as PLUTO's (Mignone et al. 2012, eq. 50-51) | 1 |

`LohnerCriterion` takes a vector as a whole (norms over its components). Along each direction,
with `a-`, `a0`, `a+` the values at `c - e`, `c`, `c + e`:

```
n = |a+ - 2 a0 + a-|
D = |a+ - a0| + |a0 - a-| + reltol (|a-| + 2 |a0| + |a+|) + abstol
indicator = sqrt(sum_d n^2 / sum_d D^2)
```

## Input

`tagging_from(tagging, denoise)` takes the input's `damn::input::Tagging` (`input/dict/amr.hpp`
reads it from `simulation/AMR/refinement/tagging`) and a model's denoise, an `int`. The setup
passes the input's `regrid.hybrid_denoise` or `regrid.mhd_denoise` (the dict's `denoise` already
their fallback), unset the model's default (`amr::default_denoise<dim>` for hybrid levels, 0 for
MHD ones):

| Key | What |
|---|---|
| `hybrid_method`, `mhd_method` | the method, one for both models: `"default"` (the default) or `"lohner-per-direction"` |
| `nbr_quantities`, `Q<i>/name`, `Q<i>/threshold` | the quantities to tag on: `B`, `Bx`, `By` or `Bz` |
| `threshold` | without `nbr_quantities`: B at this threshold (default 0.1) |
| `Q<i>/reltol`, `Q<i>/ref_magnitude` | Lohner's tolerances (`reltol`, `abstol`: default 0.01, 1e-8), as pyphare writes them per quantity, but one value for the whole criterion: quantities giving different values are refused (`tagging_from` throws), and a value given by some quantities holds for those without it too. The old `params/reltol`, `params/abstol` are refused, as pyphare refuses them |
| `hybrid_denoise`, `mhd_denoise`, `denoise` | a tag kept only if at least this many tags are in its 3^dim block (itself included), 0: every tag kept; `denoise` for a model without its own. Hybrid levels' default 2, 4, 7 (1D, 2D, 3D: a band's tip kept), MHD levels' 0; checked in [0, 3^dim] |

Quantity names are model free: they map to `B_x`.. resource names (an MHD level's); a hybrid
level's resources are `EM_B_x`.., which the caller's resource lookup resolves.

## Denoise

Isolated tags (noise, in hybrid runs) open small patches far from what needs refining. With
`denoise`, a patch's cells and a halo of its ghost cells around them are tagged (clipped to the
level where not periodic), and a tag of the patch's cells is kept only if enough of its 3^dim block
is tagged (`denoised`). The halo's tags are computed from the ghosts, which hold the neighbours'
values: a tag on a patch border is judged the same on both patches, with no exchange of tags.
The halo is tagged only where the fields' ghosts hold the criterion's stencil around it
(`field_ghost_width >= reach + 1`); otherwise a patch denoises its own tags alone.
