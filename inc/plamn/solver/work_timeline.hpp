#ifndef PLAMN_SOLVER_WORK_TIMELINE_HPP
#define PLAMN_SOLVER_WORK_TIMELINE_HPP

// when each patch of a level's threaded work ran, on which thread, and when the work and the copy
//  after it ended: a line per call into <dir>/rank.<rank>.jsonl, for
//  etc/experiments/work_timeline/analyse.py. doc/simulator/work_mode.md#timeline

#include "mkn/kul/lang/cpp/compiler/def.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>

namespace plamn::solver
{
struct WorkTimeline
{
    using Clock = std::chrono::steady_clock;

    // a patch's task: written by the thread that ran it, a cache line each
    struct alignas(64) Span
    {
        Clock::time_point t0{}, t1{};
        std::uint32_t thread = 0;
    };

    std::string dir{}; // empty: off
    int rank            = 0;
    std::size_t threads = 0; // the pools' threads, the calling thread not counted

    // off once a write failed (said on stderr): the rest of the run records nothing
    MKN_KUL_FN_SIG_RET bool on() const { return !dir.empty(); }
    // the thread driving the step, the only one that writes: on another (a task's stages, as
    //  clusters coupling lag's), recording is off, its time in its task's span
    MKN_KUL_FN_SIG_RET bool records() const
    {
        return on() and std::this_thread::get_id() == driver_;
    }

    // ln's call at stage: its patches' spans and cells (by patch index), the work from begin to
    //  work_end, the copy after to end (work_end: none)
    void record(std::size_t ln, std::string_view stage, std::string_view mode,
                Clock::time_point begin, Clock::time_point work_end, Clock::time_point end,
                std::span<Span const> spans, std::span<std::size_t const> cells);
    // a phase of the thread driving the step (kind: stage, copy, transfer, level), begin to
    //  end; phases nest (a stage's transfers inside it)
    //  (cpu: its CPU seconds, fan_out: the workers' seconds in damn::core::fan_out tasks meanwhile)
    void phase(std::size_t ln, std::string_view kind, std::string_view name,
               Clock::time_point begin, Clock::time_point end, double cpu = -1, double fan_out = 0);
    void flush();

    WorkTimeline() = default;
    WorkTimeline(WorkTimeline&&) noexcept;
    WorkTimeline& operator=(WorkTimeline&&) noexcept;
    ~WorkTimeline();

private:
    MKN_KUL_FN_SIG_RET double since_(Clock::time_point t) const;
    void stop_(std::string_view why);

    Clock::time_point start_ = Clock::now();
    std::thread::id driver_  = std::this_thread::get_id();
    std::string buffer_{};
    std::unique_ptr<std::ofstream> file_{};
};

// the calling thread's number in the timeline, the same for its lifetime
MKN_KUL_FN_SIG_RET std::uint32_t timeline_thread();

// a phase (WorkTimeline::phase) from construction to destruction, if timeline is on; name and
//  kind outlive it (literals, step_stage_names)
class TimelinePhase
{
public:
    TimelinePhase(WorkTimeline* timeline, std::size_t ln, std::string_view kind,
                  std::string_view name);
    TimelinePhase(TimelinePhase const&)            = delete;
    TimelinePhase& operator=(TimelinePhase const&) = delete;
    ~TimelinePhase();

private:
    WorkTimeline* timeline_;
    std::size_t ln_;
    std::string_view kind_, name_;
    WorkTimeline::Clock::time_point begin_{};
    double cpu_begin_      = 0; // this thread's CPU seconds at the start
    std::uint64_t fan_out_ = 0; // fan_out_busy_ns() at the start
};

// the calling thread's CPU seconds (on CPU, not waiting)
MKN_KUL_FN_SIG_RET double thread_cpu_seconds();
// damn::core::fan_out's tasks' run time so far (FanOutTo::busy_ns, set while a timeline records)
MKN_KUL_FN_SIG_RET std::atomic<std::uint64_t>& fan_out_busy_ns();



inline WorkTimeline::WorkTimeline(WorkTimeline&&) noexcept            = default;
inline WorkTimeline& WorkTimeline::operator=(WorkTimeline&&) noexcept = default;

inline WorkTimeline::~WorkTimeline()
{
    try
    {
        flush();
    }
    catch (...)
    { // a timeline is a measurement: losing its tail must not end the run
    }
}

inline void WorkTimeline::record(std::size_t const ln, std::string_view const stage,
                                 std::string_view const mode, Clock::time_point const begin,
                                 Clock::time_point const work_end, Clock::time_point const end,
                                 std::span<Span const> const spans,
                                 std::span<std::size_t const> const cells)
{
    if (!records())
        return;
    auto out = std::back_inserter(buffer_);
    std::format_to(
        out,
        R"({{"ln":{},"stage":"{}","mode":"{}","threads":{},"begin":{:.9f},"work_end":{:.9f},)"
        R"("end":{:.9f},"patches":[)",
        ln, stage, mode, threads, since_(begin), since_(work_end), since_(end));
    for (std::size_t i = 0; i < spans.size(); ++i)
        std::format_to(out, "{}[{},{},{:.9f},{:.9f},{}]", i ? "," : "", i, spans[i].thread,
                       since_(spans[i].t0), since_(spans[i].t1), cells[i]);
    buffer_ += "]}\n";
    if (buffer_.size() > (std::size_t{1} << 20))
        flush();
}

inline void WorkTimeline::phase(std::size_t const ln, std::string_view const kind,
                                std::string_view const name, Clock::time_point const begin,
                                Clock::time_point const end, double const cpu, double const fan_out)
{
    if (!records())
        return;
    std::format_to(std::back_inserter(buffer_),
                   R"({{"ln":{},"phase":"{}","kind":"{}","thread":{},"begin":{:.9f},"end":{:.9f},)"
                   R"("cpu":{:.9f},"fan_out":{:.9f}}})"
                   "\n",
                   ln, name, kind, timeline_thread(), since_(begin), since_(end), cpu, fan_out);
    if (buffer_.size() > (std::size_t{1} << 20))
        flush();
}

inline TimelinePhase::TimelinePhase(WorkTimeline* const timeline, std::size_t const ln,
                                    std::string_view const kind, std::string_view const name)
    : timeline_{timeline and timeline->records() ? timeline : nullptr}
    , ln_{ln}
    , kind_{kind}
    , name_{name}
{
    if (timeline_)
    {
        begin_     = WorkTimeline::Clock::now();
        cpu_begin_ = thread_cpu_seconds();
        fan_out_   = fan_out_busy_ns().load(std::memory_order_relaxed);
    }
}

inline TimelinePhase::~TimelinePhase()
{
    if (timeline_ and timeline_->on())
        try
        {
            timeline_->phase(ln_, kind_, name_, begin_, WorkTimeline::Clock::now(),
                             thread_cpu_seconds() - cpu_begin_,
                             1e-9
                                 * static_cast<double>(
                                     fan_out_busy_ns().load(std::memory_order_relaxed) - fan_out_));
        }
        catch (...)
        { // a measurement: never ends the run
        }
}

inline void WorkTimeline::flush()
{
    if (buffer_.empty() or !on())
        return;
    if (!file_)
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
            return stop_(ec.message());
        file_ = std::make_unique<std::ofstream>(dir + "/rank." + std::to_string(rank) + ".jsonl");
        if (!*file_)
            return stop_("not opened");
    }
    if (!(*file_ << buffer_ and file_->flush()))
        return stop_("not written");
    buffer_.clear();
}

inline void WorkTimeline::stop_(std::string_view const why)
{
    std::fprintf(stderr, "plamn: work timeline %s/rank.%d.jsonl: %.*s, recording stopped\n",
                 dir.c_str(), rank, static_cast<int>(why.size()), why.data());
    dir.clear();
    buffer_ = std::string{};
    file_.reset();
}

inline double WorkTimeline::since_(Clock::time_point const t) const
{
    return std::chrono::duration<double>(t - start_).count();
}

inline double thread_cpu_seconds()
{
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return static_cast<double>(t.tv_sec) + 1e-9 * static_cast<double>(t.tv_nsec);
}

inline std::atomic<std::uint64_t>& fan_out_busy_ns()
{
    static std::atomic<std::uint64_t> ns{0};
    return ns;
}

inline std::uint32_t timeline_thread()
{
    static std::atomic<std::uint32_t> next{0};
    thread_local std::uint32_t const mine = next.fetch_add(1, std::memory_order_relaxed);
    return mine;
}

} // namespace plamn::solver

#endif /*PLAMN_SOLVER_WORK_TIMELINE_HPP*/
