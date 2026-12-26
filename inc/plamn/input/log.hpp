#ifndef PLAMN_INPUT_LOG_HPP
#define PLAMN_INPUT_LOG_HPP

// where a simulator's std::cout goes (doc/simulator/simulator.md): the input's, no environment
//  variable. Python's: pyphare's Simulator(log_to_file=...), plamn writing it as simulation/log

#include <cstdint>
#include <string_view>

namespace mkn::kul::dao
{
template<typename E>
struct names;
} // namespace mkn::kul::dao

namespace plamn::input
{

// cli: std::cout as it is; null: dropped; rank_files: .log/<rank>.out (the directory made by
//  pyphare's log_to_file)
enum class Log : std::uint8_t { cli, null, rank_files };

} // namespace plamn::input


template<>
struct mkn::kul::dao::names<plamn::input::Log>
{
    static constexpr std::string_view of[] = {"cli", "null", "rank_files"};
};

#endif /* PLAMN_INPUT_LOG_HPP */
