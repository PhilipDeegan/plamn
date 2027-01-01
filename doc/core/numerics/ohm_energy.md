# Ohm's law and the energy of the ions and the field

With no electron pressure and no resistivity only the ions and B hold energy. Their sum is
exchanged exactly (up to the time step's error) when two conditions hold on the grid:

| | condition | in code |
|---|---|---|
| 1 | E does no work on the electrons: `sum_edges G . E = 0` for any electron flux `G = F - J` | Ohm's ideal term (`Ohm::ideal_`) |
| 2 | the ion current Ohm reads is the current the particles feel: `sum_p q w_p v_p . E(x_p) = sum_edges J_i . E` | the gather of E (`hybrid_specs::em`) against the deposit (`hybrid_specs::moments`) |

## Condition 1: the ideal term

`E = -Ve x B = -G x B / n`. G is formed on E's nodes (`G_c = P(F_c) - J_c`, F the charge flux on
the moment nodes averaged to E's), `w = B / n` on B's nodes (n averaged there), and each product is
averaged to the B node and back:

```
E_x = -P_{Bz->Ex}(w_z P_{Ey->Bz} G_y) + P_{By->Ex}(w_y P_{Ez->By} G_z)      (cyclic)
```

The two point averages `P_{a->b}` and `P_{b->a}` are transposes of each other, so the map G -> E is
antisymmetric and `sum G . E = 0` on a periodic grid, for any n > 0. n must sit between the two
averages: `G / n` formed on the edges first breaks the antisymmetry. Averaging Ve and B separately
to the E node and multiplying there does not cancel: particle noise then feeds a steady gain of
grid scale B. The term reads n and F one node beyond the box E is computed on, J one edge beyond.

Test: `tst/plamn/core/numerics/ohm/test_ohm_work.cpp` (1D to 3D; the former form fails it).

## Condition 2: E read through the moment nodes

F is deposited on the moment nodes with the density's weights `S_i(x_p)`. Ohm's ion current on an
E node is that flux averaged there, `J_i(j + 1/2) = (F_j + F_j+1) / 2`. Along each of E's dual
directions the gather weighs dual node `j + 1/2` by `(S_j + S_j+1) / 2` (`mesh::Weighing::averaged`,
`order + 2` nodes from the primal start - 1); swapping the sums,

```
sum_p w_p v_p E(x_p) = sum_j E(j + 1/2) sum_p w_p v_p (S_j + S_j+1) / 2 = sum_j E(j + 1/2) (F_j + F_j+1) / 2
```

so the work of E on the particles is exactly the work of Ohm's ion current, with the density's own
shape (`V_e = (J_i - J) / n`: both smoothings of the particles alike). B is read at its own
centering (dual weights); E's components on the moment nodes (E_z in 2D, E_y and E_z in 1D) with the
density's weights.

- The read is E averaged to the moment nodes first, then read as n is: a filter
  `cos(k dx / 2)` along each dual direction, the one the averaged current has too.
- It reaches one dual node further left than the primal stencil (`stencilReach`, 2 at order 2,
  inside the ghost widths).

Test: `MeshOpsTest.gatherOfEIsTheTransposeOfTheAveragedFlux`
(`tst/plamn/core/numerics/mesh/test_mesh_ops.cpp`, 1D to 3D, orders 1 to 3, particles in the
ghost cells too).

## Refined levels

Only the node quantities cross levels: the charge density and flux are coarsened at a
synchronization and refined onto a refined level's level ghosts (time interpolated between the
coarser level's step start and end, `HybridLevel::fill_moment_level_ghosts`); the current on E's
nodes is always the average Ohm forms on each level, so it is the node flux's average there too.
The level ghosts are needed because Ohm reads the node one beyond the level, which the level ghost
particles' deposits do not complete.

A hybrid level over an MHD level gets no such fill: its level ghost particles, spawned over the
particle ghost width (the larger of the cell jump and the level ghost width), must complete the
node themselves. That needs 2 cells at order 1 and 3 at orders 2 and 3
(`ohmLevelGhostParticleWidth`), so only order 1 with a cell jump of 2 (the default) runs; the rest
is refused (`Models`; #378: the node's moments from MHD's primitives to come).
