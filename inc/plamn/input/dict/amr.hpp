#ifndef PLAMN_INPUT_DICT_AMR_HPP
#define PLAMN_INPUT_DICT_AMR_HPP

#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/regrid.hpp"
#include "plamn/input/simulation.hpp"

#include "damn/input/amr.hpp"

#include "mkn/kul/dao.hpp"
#include "mkn/kul/dao/one_of.hpp"

#include <cstddef>
#include <map>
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
        tagging.threshold = *threshold;
        // pyphare writes the simulation's one method for each model's levels
        auto const hybrid = r.maybe<std::string>(t + "hybrid_method");
        auto const mhd    = r.maybe<std::string>(t + "mhd_method");
        if (hybrid and mhd and *hybrid != *mhd)
            input::detail::fail("AMR: one tagging method for every model, not " + *hybrid + " and "
                                + *mhd);
        tagging.method = hybrid ? *hybrid : mhd.value_or(tagging.method);
        if (r.find(t + "params")) // the old tolerances: pyphare refuses them too, now
            input::detail::fail("AMR/refinement/tagging/params: a quantity's own reltol and "
                                "ref_magnitude (Q<i>/reltol, Q<i>/ref_magnitude)");
        for (int i = 0, n = r.maybe<int>(t + "nbr_quantities").value_or(0); i < n; ++i)
        {
            auto const q       = t + "Q" + std::to_string(i) + "/";
            auto& quantity     = tagging.quantities.emplace_back();
            quantity.name      = r.need<std::string>(q + "name");
            quantity.threshold = r.need<double>(q + "threshold");
            if (auto* node = r.find(q.substr(0, q.size() - 1)))
                for (auto const& [key, child] : *node) // the criterion's own: reltol...
                    if (key != "name" and key != "threshold")
                        quantity.parameters.push_back({key, r.need<double>(q + key)});
        }
        for (int l = 1; l < amr.max_nbr_levels; ++l)
        {
            auto const lp = t + "tag_boxes/L" + std::to_string(l) + "/";
            auto const nb = r.maybe<int>(lp + "nbr_boxes");
            if (!nb)
                break;
            auto& level = tagging.tag_boxes.emplace_back();
            for (int i = 0; i < *nb; ++i)
            {
                auto const bp = lp + "B" + std::to_string(i) + "/";
                level.push_back({.lower = r.per_dimension<int>(bp + "lower", dim),
                                 .upper = r.per_dimension<int>(bp + "upper", dim)});
            }
        }
        amr.refinement.set<Refinement::tagging>(std::move(tagging));
    }
    return amr;
}

// AMR/regrid_mode (normal, high, auto), else pyphare's AMR/regrid: always, high (every offer);
//  auto, pyphare's default, plamn's (normal); AMR/refinement/tagging/{pretag, hybrid_denoise,
//  mhd_denoise}, denoise both models' where a model's own is not given
inline Regrid regrid(Reader& r)
{
    std::string const a = simulation + "AMR/", t = a + "refinement/tagging/";
    Regrid regrid;
    auto const phare = r.maybe<std::string>(a + "regrid");
    if (phare and *phare != "auto" and *phare != "always")
        input::detail::fail("AMR/regrid: auto or always, not " + *phare);
    if (phare == "always")
        regrid.mode = Regrid::Mode::high;
    if (auto const mode = r.maybe<std::string>(a + "regrid_mode"))
        mkn::kul::dao::parse(*mode, regrid.mode, a + "regrid_mode");
    regrid.pretag         = r.maybe<bool>(t + "pretag").value_or(regrid.pretag);
    auto const denoise    = r.maybe<int>(t + "denoise"); // both models', a model's own first
    regrid.hybrid_denoise = r.maybe<int>(t + "hybrid_denoise");
    regrid.mhd_denoise    = r.maybe<int>(t + "mhd_denoise");
    if (!regrid.hybrid_denoise)
        regrid.hybrid_denoise = denoise;
    if (!regrid.mhd_denoise)
        regrid.mhd_denoise = denoise;
    return regrid;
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
