# The ions and the resistive friction

Ohm's law's resistive term, `+eta J` in E, is the friction the ions exert on the electrons. By
Newton's third law the ions feel its reaction, `-eta J`. Pushed with Ohm's E they would feel
`+eta J` instead, and the energy of the ions and B would change as

| ions pushed with | d(W_ions + W_B)/dt |
|---|---|
| Ohm's E (`+eta J`) | `-eta ∫ J² + eta ∫ n V_i · J`: the second term has no sign, the energy can grow |
| `E - eta J` | `-eta ∫ J²`: never positive |

A 1D Alfvén wave at `k d_i = 0.4`, `eta = 1` (`Te = 0`, 100 cells, `dt = 0.005`, to `t = 20`):

| ions pushed with | W_ions + W_B | the wave's amplitude |
|---|---|---|
| Ohm's E (`+eta J`) | falls to `t ~ 5`, then rises to `2.6e-3` above its start | 1.28 x its start, growing |
| `E - eta J` | falls at every sample (`-1.6e-3` by the end) | at most its start, 0.19 x at the end |

The growth is slow: it shows once the damped part of the wave is gone, and at small `eta` it takes
far longer (about a million steps an e-folding at `eta = 1e-3`).

## In the solver

Under resistivity (`simulation/ohm/resistivity > 0`) the patch has `emIons`: `emAvg`'s B, and its
own E (`EMIons_E`, the `ion_push` set), set before each push (`solver/hybrid/advance.hpp`,
`ion_push_field`) as

```
E_ions = E_avg - eta curl(B_avg)
```

on every E node of the patch, ghosts included (the push reads them; they are filled in `EMAvg_E`
by then). J and E share their centering, so `eta J` needs no projection. `curl(B)_c` differs B
along the other directions only: on the ghost box's outer layer along those it would need B past
the ghost box, and there it is the next layer in's; along its own direction it is exact. Tiled
patches compute it on leased untiled copies of `EMAvg_E`, `EMAvg_B` and `EMIons_E`, written back
into every tile's ghost box when released: a tile's particles read its ghosts up to the outer
layer (a particle of its first cell half a step out, at order 1 with cell jump 1), where a tile's
own curl would lack its neighbours' B. Every mover reads `emIons`. Without
resistivity `emIons.E` is a view of `EMAvg_E`: nothing is computed or allocated, and runs are
unchanged.

`emAvg` itself keeps Ohm's E: Faraday and the coupling with MHD read it.
(`core/numerics/ion_friction/ion_friction_transformer.hpp`)

Every population feels the same `-eta J`. With several populations the friction between them (a
drag on each population by its own velocity, and a matching term in Ohm's law) is not modelled:
the total reaction and the energy rate are those above.

## Tests

- `tst/plamn/core/numerics/ion_friction/test_ion_friction.cpp`: `E - eta curl(B)` at every node
  of the ghost box, one layer in on its outer layer along the other directions than the
  component's, 1D to 3D; tiled (on untiled copies written back) as untiled at every point of every
  tile's ghost box.
- `tst/plamn/python/test_ion_friction.py`: the Alfvén wave above: W_ions + W_B gains at most
  `1e-6` between samples (`+eta J`: up to `8e-4`) and the amplitude never passes its start.
