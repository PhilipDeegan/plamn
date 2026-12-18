# Leases

`amr/leases.hpp`: tiled fields during whole level operations.

On tiled fields, damn's schedules (copies, refine, coarsen, regrid) work on untiled temporaries
(`amr/untiled.hpp`), leased on every patch of a level for the names an operation touches:

| Lease | For |
|---|---|
| `read` | names an operation reads |
| `fill` | names it writes |
| `sum` | names it sums borders into |

`fill` and `sum` leases are written back into every tile's ghost box when released, inner tile
ghosts included.

An `amr::Leases` releases its leases when the operation ends, an exception included. The destination
lease is taken first, so where a name is both read and written, the write wins.

Untiled patches lease nothing: the same calls compile to no-ops.
