#ifndef PLAMN_CORE_TUNING_HPP
#define PLAMN_CORE_TUNING_HPP

// the run's performance settings, process wide: the input's simulation/tuning
//  (doc/simulator/knobs.md#tuning), set at the simulator's setup before any patch is made

#include "mkn/kul/dao.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <tuple>

namespace plamn::core
{
struct Tuning
{
    // a chunked particle array's gaps, a fraction of its border cells' particles; none: the
    //  layout's (default_over_alloc)
    std::optional<double> over_alloc{};
    // a chunked domain array's border cells' weight in its gaps, 1 inside
    double chunk_border = 3.;
    // host threads for the per patch GPU steps (multi Boris), 1 or above
    std::size_t stream_threads = 1;
    // a GPU tile deposit's staging forced (shared_all, shared_one, global; throws if it can't
    //  fit); empty: the fewest passes that fit
    std::string gpu_tile_deposit{};
    // a GPU deposit's particles a shell cell on average from which a warp deposits a cell
    std::size_t gpu_warp_cell_min_ppc = 16;
    // threads settling the moved particles beside the solver; none: every worker but one, 0:
    //  on the solver's thread
    std::optional<std::size_t> settle_threads{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"over_alloc", self.over_alloc},
                          dao::kv{"chunk_border", self.chunk_border},
                          dao::kv{"stream_threads", self.stream_threads},
                          dao::kv{"gpu_tile_deposit", self.gpu_tile_deposit},
                          dao::kv{"gpu_warp_cell_min_ppc", self.gpu_warp_cell_min_ppc},
                          dao::kv{"settle_threads", self.settle_threads}};
    }
};

// the run's, process wide: the defaults until a simulator's setup sets the input's
Tuning& tuning();



inline Tuning& tuning()
{
    static Tuning t{};
    return t;
}

} // namespace plamn::core

#endif // PLAMN_CORE_TUNING_HPP
