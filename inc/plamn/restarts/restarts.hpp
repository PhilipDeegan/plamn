#ifndef PLAMN_RESTARTS_RESTARTS_HPP
#define PLAMN_RESTARTS_RESTARTS_HPP

// what the restarts keep: where they go, when they are due, the one to load:
// doc/restarts/restarts.md

#include "plamn/input/restarts.hpp"

#include "damn/comm/broadcast.hpp"

#include "mkn/kul/lang/cpp/compiler/def.hpp"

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
    std::chrono::steady_clock::time_point start;
};

// the input's restarts (input/restarts.hpp), checked; the wall clock starts now
void setup(Restarts& r, input::Restarts const& in);
// a restart due at timestamp (step dt): one of the write timestamps, or an elapsed time passed
//  (rank 0's clock: every rank decides the same, collective). Not at the time loaded from (start)
MKN_KUL_FN_SIG_RET bool due(Restarts& r, double timestamp, double dt, double start);



inline void setup(Restarts& r, input::Restarts const& in)
{
    input::check(in);
    r.start      = std::chrono::steady_clock::now();
    r.dir        = in.dir;
    r.timestamps = in.timestamps;
    r.elapsed    = in.elapsed;
    r.serialized = in.serialized;
    r.load_path  = in.load_path;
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
