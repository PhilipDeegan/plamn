#ifndef PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_PARTICLES_MOVING_HPP
#define PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_PARTICLES_MOVING_HPP

// a level's patches pushed (MultiBoris), a backend of steps per particle layout:
//  doc/core/numerics/particles_synchronised_mover/moving/particles_moving.md

#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/aos4soa_chunked_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/aos_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/def_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_chunked_wints_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/soa_moving.hpp" // IWYU pragma: export
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/tiled_moving.hpp" // IWYU pragma: export

#include "damn/core/def/detail/mkn_gpu.hpp"
#if DAMN_HAVE_MKN_GPU
#include "plamn/core/numerics/particles_synchronised_mover/moving/detail/multi_boris_mkn.hpp" // IWYU pragma: export
#endif

#endif // PLAMN_CORE_NUMERICS_PARTICLES_SYNCHRONISED_MOVER_MOVING_PARTICLES_MOVING_HPP
