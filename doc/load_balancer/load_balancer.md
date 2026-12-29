# Load balancer

`load_balancer::LoadBalancer` (`inc/plamn/load_balancer/load_balancer.hpp`) is data: its input
(`Spec`: `simulation/AMR/loadbalancing`), the automatic mode's check (when it gathers the
workloads next) and the decomposition log ([decomposition_log.md](decomposition_log.md)).
`LoadBalancer::from(sim, level0_hybrid)` reads them from the input's `simulation` (`Spec::from`,
`DecompositionLog::from`): pyphare's `LoadBalancer` writes the rebalances, plamn's
`ph.partition(...)` the partition (`plamn/load_balancing.py`, into the input's `Decomposition`).
Rebalancing is an opt-out:

- **Not registered** (pyphare: `active` false): on with a hybrid level 0, in `nppc` mode at
  tolerance 0.05 (`input::LoadBalancing`'s defaults), off with an MHD level 0.
- **Registered:** off without a cadence, `next_rebalance` 0 when automatic, `every` 0 otherwise
  (`LoadBalancing::rebalances`); `on_init` alone does not turn it on.
- **Level 0 MHD:** off either way, for now.
- A rebalance runs with tagging only (it regrids the finer levels on their clustered boxes);
  `should_rebalance` checks that at run time.

The Simulator holds one and calls the operations beside it:

| Header | |
|---|---|
| `weights.hpp` | `box_weights` (before any particle: the particles a box will hold), `particle_weights` (the particles it holds, or will after a split): summed over the ranks |
| `rebalance.hpp` | `should_rebalance`: due this step (`every`, `on_init`, or automatic: imbalanced beyond `tolerance`); `state`, `check` (`-DDAMN_SUPER_DEBUG`): a rebalance changes no value |
| `record.hpp` | `open_log`: the decomposition log's file truncated, last of the setup (a run rejected before keeps the previous log); `record`: a line of it |

A rebalance itself (level 0 decomposed again, every level's data moved to its new owners) is the
Simulator's `rebalance_`: it conducts the hierarchy's regrids.
