#ifndef PLAMN_INPUT_DICT_MODELS_HPP
#define PLAMN_INPUT_DICT_MODELS_HPP

#include "plamn/input/def.hpp"
#include "plamn/input/dict/reader.hpp"
#include "plamn/input/models.hpp"

#include <optional>
#include <string>
#include <vector>

// the simulation's models from simulation/models (input/dict/reader.hpp)
namespace plamn::input::dict
{

// pyphare's model_options names: HybridModel, MHDModel, FullyKineticModel; none given, the build's
inline std::vector<Model> models(Reader& r)
{
    std::vector<Model> out;
    for (auto const& name : r.maybe<std::vector<std::string>>(simulation + "models")
                                .value_or(std::vector<std::string>{}))
        if (name == "HybridModel")
            out.push_back(Model::hybrid);
        else if (name == "MHDModel")
            out.push_back(Model::mhd);
        else if (name == "FullyKineticModel")
            out.push_back(Model::fully_kinetic);
        else
            input::detail::fail("simulation/models: no model " + name);
    return out;
}

} // namespace plamn::input::dict

#endif /* PLAMN_INPUT_DICT_MODELS_HPP */
