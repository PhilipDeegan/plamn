#ifndef PLAMN_CORE_MODELS_EXTERNAL_FIELD_DEF_HPP
#define PLAMN_CORE_MODELS_EXTERNAL_FIELD_DEF_HPP

#include <cstdint>

namespace plamn::core
{
// an external field's vector potential, by pyphare's names (pharein/external_field.py writes
//  their values: the ExternalFieldUpdaterType enum)
enum class ExternalFieldType : std::uint8_t { Dipole, UserDefined };

} // namespace plamn::core

#endif // PLAMN_CORE_MODELS_EXTERNAL_FIELD_DEF_HPP
