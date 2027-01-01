#ifndef PLAMN_INPUT_MODELS_HPP
#define PLAMN_INPUT_MODELS_HPP

#include "plamn/input/def.hpp"

#include <cstdint>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

// the models of a simulation and the levels each owns (doc/input.md): levels [0, max_mhd_level)
//  MHD, the rest hybrid; the fully kinetic model alone, every level its
namespace plamn::input
{

enum class Model : std::uint8_t { hybrid, mhd, fully_kinetic, count };

} // namespace plamn::input


template<>
struct mkn::kul::dao::names<plamn::input::Model>
{
    static constexpr std::string_view of[] = {"hybrid", "mhd", "fully_kinetic"};
};


namespace plamn::input
{

// the MHD levels' count of max_levels: max_mhd_level, else (pyphare's default) every level if MHD
//  is the only model, none otherwise. models: the input's, none the build's (mhd_alone: whether
//  it has MHD alone); given, they must be the levels' (MHD below some level, hybrid above)
int mhd_levels(std::vector<Model> const& models, std::optional<int> max_mhd_level, int max_levels,
               bool mhd_alone);

// whether some level may be MHD, before the levels are known: max_mhd_level above 0, else the
//  models (none: the build's, mhd_alone; unknown: maybe)
bool mhd_possible(std::vector<Model> const& models, std::optional<int> max_mhd_level,
                  std::optional<bool> mhd_alone);

inline int mhd_levels(std::vector<Model> const& models, std::optional<int> const max_mhd_level,
                      int const max_levels, bool const mhd_alone)
{
    auto const has = [&](Model const m) { return std::ranges::find(models, m) != models.end(); };
    for (auto const m : models)
        if (m >= Model::count)
            detail::fail("models: hybrid, mhd or fully_kinetic");
    if (has(Model::fully_kinetic) and models.size() != 1)
        detail::fail("models: the fully kinetic model with another");
    bool const particles = has(Model::hybrid) or has(Model::fully_kinetic);
    bool const alone     = models.empty() ? mhd_alone : !particles;
    int const levels     = max_mhd_level.value_or(alone ? max_levels : 0);
    if (levels < 0 or levels > max_levels)
        detail::fail("max_mhd_level " + std::to_string(levels) + " outside [0, max_nbr_levels "
                     + std::to_string(max_levels) + "]");
    if (!models.empty() and ((levels > 0) != has(Model::mhd) or (levels < max_levels) != particles))
        detail::fail("models and max_mhd_level disagree");
    return levels;
}

inline bool mhd_possible(std::vector<Model> const& models, std::optional<int> const max_mhd_level,
                         std::optional<bool> const mhd_alone)
{
    if (max_mhd_level)
        return *max_mhd_level > 0;
    if (models.empty())
        return mhd_alone.value_or(true);
    return std::ranges::find(models, Model::mhd) != models.end();
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_MODELS_HPP */
