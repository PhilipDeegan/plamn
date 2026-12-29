#ifndef PLAMN_INPUT_DEF_HPP
#define PLAMN_INPUT_DEF_HPP

#include <stdexcept>
#include <string>

namespace plamn::input::detail
{

// an input refused: "plamn::input: <what>"
[[noreturn]] inline void fail(std::string const& what)
{
    throw std::runtime_error("plamn::input: " + what);
}

} // namespace plamn::input::detail

#endif /* PLAMN_INPUT_DEF_HPP */
