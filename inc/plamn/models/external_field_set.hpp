#ifndef PLAMN_MODELS_EXTERNAL_FIELD_SET_HPP
#define PLAMN_MODELS_EXTERNAL_FIELD_SET_HPP

// the input's external field as a model's set (damn/amr/set_spec.hpp)

#include "damn/amr/set_spec.hpp"

#include <array>
#include <vector>

namespace plamn::models
{
// the input's external field (core/models/external_field.hpp) on a model's patches: B0, and
//  dB0/dt when it depends on time; none without one
struct ExternalFieldSet
{
    bool on              = false;
    bool depends_on_time = false;
};

// its set: set again after a regrid (Simulator::set_external_field_), remapped; b: B's
//  component quantities
template<typename Scalar>
void add_external_field(std::vector<damn::amr::SetSpec<Scalar>>& sets,
                        ExternalFieldSet const external, std::array<Scalar, 3> const& b)
{
    if (!external.on)
        return;
    damn::amr::SetSpec<Scalar> set{"external_field", damn::amr::OnRegrid::remap};
    set.vector("EM_B0", b);
    if (external.depends_on_time)
        set.vector("EM_dB0dt", b);
    sets.push_back(set);
}

} // namespace plamn::models

#endif // PLAMN_MODELS_EXTERNAL_FIELD_SET_HPP
