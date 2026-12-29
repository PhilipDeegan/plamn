#ifndef PLAMN_RESET_HPP
#define PLAMN_RESET_HPP

#include "damn/reset.hpp" // IWYU pragma: export

namespace plamn
{
// plamn as before setup, and damn under it (damn::reset): between simulations in one process
//  (pyphare's life cycle reset), and before MPI_Finalize
inline void reset()
{
    damn::reset();
}
} // namespace plamn

#endif // PLAMN_RESET_HPP
