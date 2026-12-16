# Load balancer

`load_balancer::LoadBalancer` (`inc/plamn/load_balancer/load_balancer.hpp`) is data: its input
(`Spec`: `simulation/AMR/loadbalancing`), the automatic mode's check (when it gathers the
workloads next) and the decomposition log ([decomposition_log.md](decomposition_log.md)). The
Simulator holds one and calls the operations beside it:

| Header | |
|---|---|
| `setup.hpp` | `setup_partition`, `setup`: the input and its `PLAMN_` overrides; `setup_log`: the decomposition log, last of the setup (a run rejected before keeps the previous log) |
| `weights.hpp` | `box_weights` (before any particle: the particles a box will hold), `particle_weights` (the particles it holds, or will after a split): summed over the ranks |
| `rebalance.hpp` | `should_rebalance`: due this step (`every`, `on_init`, or automatic: imbalanced beyond `tolerance`); `state`, `check` (`-DDAMN_SUPER_DEBUG`): a rebalance changes no value |
| `record.hpp` | `record`: a line of the decomposition log |

A rebalance itself (level 0 decomposed again, every level's data moved to its new owners) is the
Simulator's `rebalance_`: it conducts the hierarchy's regrids.
