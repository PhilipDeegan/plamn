#ifndef PLAMN_INPUT_RESTARTS_HPP
#define PLAMN_INPUT_RESTARTS_HPP

#include "plamn/input/def.hpp"

#include "mkn/kul/dao.hpp"

#include <cmath>
#include <initializer_list>
#include <string>
#include <tuple>
#include <vector>

// the restarts (doc/restarts/restarts.md): where they go, when they are due, the one to load
namespace plamn::input
{

// dir: where they go, none written when empty. timestamps: the simulation times to write at;
//  elapsed: seconds of wall time after setup. serialized: the simulation pyphare serialized, kept
//  in each. load_path: the restart to start from, none when empty
struct Restarts
{
    std::string dir{};
    std::vector<double> timestamps{}, elapsed{};
    std::string serialized{}, load_path{};

    static auto fields(auto& self)
    {
        namespace dao = mkn::kul::dao;
        return std::tuple{dao::kv{"dir", self.dir}, dao::kv{"timestamps", self.timestamps},
                          dao::kv{"elapsed", self.elapsed}, dao::kv{"serialized", self.serialized},
                          dao::kv{"load_path", self.load_path}};
    }
};

// timestamps and elapsed finite and not negative, and given only with a dir
void check(Restarts const& restarts);

inline void check(Restarts const& restarts)
{
    for (auto const* times : {&restarts.timestamps, &restarts.elapsed})
        for (auto const t : *times)
            if (!std::isfinite(t) or t < 0)
                detail::fail("restarts: times finite and 0 or above, not " + std::to_string(t));
    if (restarts.dir.empty() and !(restarts.timestamps.empty() and restarts.elapsed.empty()))
        detail::fail("restarts: times without a dir");
}

} // namespace plamn::input

#endif /* PLAMN_INPUT_RESTARTS_HPP */
