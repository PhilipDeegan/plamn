#ifndef PLAMN_RESTARTS_RESTARTS_HPP
#define PLAMN_RESTARTS_RESTARTS_HPP

// what the restarts keep: where they go, when they are due, the one to load:
// doc/restarts/restarts.md

#include "plamn/initializer/data_provider.hpp"

#include "damn/comm/broadcast.hpp"

#include "dict.hpp"
#include "mkn/kul/lang/cpp/compiler/def.hpp"
#include "mpi.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>

namespace plamn::restarts
{
struct Restarts
{
    std::string dir, serialized, load_path;  // load_path: set to restart from it
    std::vector<double> timestamps, elapsed; // elapsed: seconds of wall time after setup
    std::size_t next_elapsed = 0;
    double restart_time      = 0;
    std::chrono::steady_clock::time_point start;
};

// simulation/restarts; the wall clock starts now
void setup(Restarts& r, initializer::Dict const& dict);
// a restart due at timestamp (step dt): one of the write timestamps, or an elapsed time passed
//  (rank 0's clock: every rank decides the same, collective). Not at the time loaded from (start)
MKN_KUL_FN_SIG_RET bool due(Restarts& r, double timestamp, double dt, double start);



inline void setup(Restarts& r, initializer::Dict const& dict)
{
    r.start        = std::chrono::steady_clock::now();
    auto const get = [&](std::string const& key, auto const fallback) {
        return cppdict::get_value(dict, "simulation/restarts/" + key, fallback);
    };
    r.dir          = get("filePath", std::string{});
    r.timestamps   = get("write_timestamps", std::vector<double>{});
    r.elapsed      = get("elapsed_timestamps", std::vector<double>{});
    r.serialized   = get("serialized_simulation", std::string{});
    r.load_path    = get("loadPath", std::string{});
    r.restart_time = get("restart_time", 0.);
    std::sort(r.elapsed.begin(), r.elapsed.end());
}

inline bool due(Restarts& r, double const timestamp, double const dt, double const start)
{
    if (r.dir.empty())
        return false;
    if (!r.load_path.empty() and timestamp == start)
        return false; // just loaded from it

    bool is_due = std::any_of(r.timestamps.begin(), r.timestamps.end(),
                              [&](auto const t) { return std::abs(t - timestamp) < dt / 2; });
    if (r.next_elapsed < r.elapsed.size())
    {
        double seconds
            = std::chrono::duration<double>(std::chrono::steady_clock::now() - r.start).count();
        damn::comm::broadcast(seconds, 0);
        if (seconds >= r.elapsed[r.next_elapsed])
        {
            is_due = true;
            while (r.next_elapsed < r.elapsed.size() and seconds >= r.elapsed[r.next_elapsed])
                ++r.next_elapsed;
        }
    }
    return is_due;
}

} // namespace plamn::restarts

#endif // PLAMN_RESTARTS_RESTARTS_HPP
