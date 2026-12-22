#ifndef PLAMN_INPUT_DICT_AMR_HPP
#define PLAMN_INPUT_DICT_AMR_HPP

#include "plamn/input/dict/reader.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/input/amr.hpp"

#include "mkn/kul/dao.hpp"
#include "mkn/kul/dao/one_of.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

// mesh refinement and load balancing from simulation/AMR (input/dict/reader.hpp)
namespace plamn::input::dict
{

// refinement/tagging/method none: given boxes (refinement/boxes/L<l>/B<b>), else (auto) tagging,
//  the model's tagger hybrid_method
inline damn::input::Amr amr(Reader& r, std::size_t const dim)
{
    using damn::input::Refinement;
    std::string const a = simulation + "AMR/";
    damn::input::Amr amr;
    amr.max_nbr_levels = r.maybe<int>(a + "max_nbr_levels").value_or(amr.max_nbr_levels);
    amr.smallest_patch_size
        = r.maybe<std::vector<int>>(a + "smallest_patch_size").value_or(std::vector<int>{});
    amr.largest_patch_size
        = r.maybe<std::vector<int>>(a + "largest_patch_size").value_or(std::vector<int>{});
    amr.nesting_buffer
        = r.maybe<std::vector<int>>(a + "nesting_buffer").value_or(std::vector<int>{});
    amr.tag_buffer = r.maybe<int>(a + "tag_buffer").value_or(amr.tag_buffer);
    if (auto const c = r.maybe<std::string>(a + "clustering"))
        mkn::kul::dao::parse(*c, amr.clustering, a + "clustering");
    amr.refinement_order = r.maybe<int>(a + "refinement/order").value_or(amr.refinement_order);

    std::string const t = a + "refinement/tagging/";
    r.maybe<std::string>(t + "method"); // a threshold is tagging, as the setup reads it
    auto const threshold = r.maybe<double>(t + "threshold");
    if (!threshold)
    {
        damn::input::RefinementBoxes boxes;
        auto const b = a + "refinement/boxes/";
        r.maybe<int>(b + "nbr_levels"); // the levels are those given, L0 on, below the most
        for (int l = 0; l + 1 < amr.max_nbr_levels; ++l)
        {
            auto const lp = b + "L" + std::to_string(l) + "/";
            auto const nb = r.maybe<int>(lp + "nbr_boxes");
            if (!nb)
                break;
            auto& level = boxes.levels.emplace_back();
            for (int i = 0; i < *nb; ++i)
            {
                auto const bp = lp + "B" + std::to_string(i) + "/";
                level.push_back({.lower = r.per_dimension<int>(bp + "lower", dim),
                                 .upper = r.per_dimension<int>(bp + "upper", dim)});
            }
        }
        amr.refinement.set<Refinement::boxes>(std::move(boxes));
    }
    else
    {
        damn::input::Tagging tagging;
        tagging.method    = r.maybe<std::string>(t + "hybrid_method").value_or(tagging.method);
        tagging.threshold = *threshold;
        amr.refinement.set<Refinement::tagging>(std::move(tagging));
    }
    return amr;
}

// none (not registered) if AMR/loadbalancing/active is missing or false: pyphare writes the node
//  always, active false only when no LoadBalancer is declared and refinement is by boxes
inline std::optional<LoadBalancing> load_balancing(Reader& r)
{
    std::string const l   = simulation + "AMR/loadbalancing/";
    bool const registered = r.maybe<bool>(l + "active").value_or(false);
    LoadBalancing lb; // read either way: pyphare writes its defaults
    lb.mode           = r.maybe<std::string>(l + "mode").value_or(lb.mode);
    lb.tolerance      = r.maybe<double>(l + "tolerance").value_or(lb.tolerance);
    lb.automatic      = r.maybe<bool>(l + "auto").value_or(lb.automatic);
    lb.next_rebalance = r.maybe<std::size_t>(l + "next_rebalance").value_or(lb.next_rebalance);
    lb.max_next_rebalance
        = r.maybe<std::size_t>(l + "max_next_rebalance").value_or(lb.max_next_rebalance);
    lb.next_rebalance_backoff = r.maybe<std::size_t>(l + "next_rebalance_backoff_multiplier")
                                    .value_or(lb.next_rebalance_backoff);
    lb.every                  = r.maybe<std::size_t>(l + "every").value_or(lb.every);
    lb.on_init                = r.maybe<bool>(l + "on_init").value_or(lb.on_init);
    if (!registered)
        return std::nullopt;
    return lb;
}

inline Decomposition decomposition(Reader& r)
{
    std::string const d = simulation + "AMR/decomposition/";
    std::string const l = simulation + "AMR/loadbalancing/"; // where plamn's partition writes
    Decomposition dc;
    dc.partition = r.maybe<std::string>(l + "partition").value_or(dc.partition);
    dc.spill     = r.maybe<double>(l + "spill").value_or(dc.spill);
    dc.near_band = r.maybe<int>(l + "near_band").value_or(dc.near_band);
    dc.log       = r.maybe<std::string>(d + "log").value_or(dc.log);
    dc.every     = r.maybe<int>(d + "every").value_or(dc.every);
    return dc;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_AMR_HPP */
