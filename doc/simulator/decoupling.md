# Decoupling: `Simulation(decoupling=...)`

A level's cells split by what its finer level reads within a step, chopped into patches of one
class each (damn's `Decompose::coupling`, its `doc/amr/decompose.md#coupling`):

| Class | Cells | Values |
|---|---|---|
| coupled | within `band` cells of the finer level's boxes, coarsened | exact: the finer level reads them |
| edge | `edge` cells around those | may be incomplete until the decoupled part catches up |
| decoupled | the rest | free to step beside the finer level |

```python
ph.Simulation(..., decoupling=ph.decoupling(mode="band"))  # band: the ghost width + 1
ph.Simulation(..., decoupling=ph.decoupling(mode="band", band=3, edge=4))
```

`ph.decoupling(mode="band", **params)` (`plamn.decoupling.decoupling`) builds the mode's spec
and checks it; `Simulation(decoupling=...)` takes such a spec, or a dict of the same
arguments (`{"mode": "band", "band": 3}`) made into it ([knobs.md](knobs.md)). Without one: none.

| `ph.decoupling(mode=...)`: class (`plamn/decoupling.py`) | dict, under `simulation/AMR/decoupling/` | Levels |
|---|---|---|
| none: `NoDecoupling()` | `mode` none | chopped as without decoupling |
| band: `Band(band=None, edge=0)` | `mode` band, `band/band` (-1: None), `band/edge` | the classes chopped apart |

- `band` None: the model's field ghost width + 1 (`Simulator::coupling_`), the cells the finer
  level's coarse-to-fine interpolation reads.
- `edge`: the ghost reach times the in-step exchanges across the boundary. Staleness from the
  decoupled cells not stepped yet stops there, short of the coupled cells. 0: no edge class.
- the dict reader (`inc/plamn/input/dict/coupling.hpp`) reads it into the input's `Decoupling`
  (`inc/plamn/input/decoupling.hpp`, damn's `OneOf`, `DecouplingSpec` in the simulator): an
  unknown mode throws, and `check` a mode without its tree.
- A level is chopped by its classes only when the finer level's boxes are known as it is made:
  initialization with refinement boxes, pretag or tag boxes, and every rebalance (all levels
  decomposed together, any partition). A level a regrid makes alone is chopped as without
  decoupling, and level 0 keeps its patches until the next rebalance.

## Without a simulation

`plamn_etc.decompose_<dim>(..., band=, edge=)` chops as a run does; `plamn_etc.coupling_<dim>`
and `NoDataHierarchy.coupling(band=None, edge=0)` give each patch's class, and
`NoDataHierarchy.hierarchy(coupling=...)` a `coupling` field to plot (2 coupled, 1 edge, 0
decoupled).
