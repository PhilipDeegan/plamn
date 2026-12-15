# Level fields (`simulator/level_field.hpp`)

`Simulator::level_field(name, ln)` reads a field over a level, every rank's (collective), for
tests and plots. Boxes are what moves: each patch adds its field's domain box and the box's
values in C order (`LevelFieldBuilder::add`), `gather()` exchanges them over the ranks (a box as
its `2 dim` ints, the values as one block), and `build()` makes the boxes disjoint: where patches
share points (primal borders), the first box added (rank by rank, patch by patch) keeps them;
each later box is what the boxes before it leave of it (`Box::remove`).

`LevelField`: those boxes, their values box after box (each in C order), and per direction
whether the field is dual there (a point at index + 1/2 cells).

Points are derived where needed:

- `level_values(name, ln)`: one value per point, in point order, the same for any decomposition
  (the boxes' order is not);
- python: `level_field` returns `(boxes as (lower, upper), values, dual)`;
  `plamn.amr.level_points(boxes)` gives the points (a row each, the values' order),
  `level_points_values(level_field)` the points and values in point order.
