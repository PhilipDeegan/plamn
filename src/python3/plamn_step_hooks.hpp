#ifndef PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP
#define PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP

// Simulator.advance_with(hooks): a level 0 step as advance(), each of the stepper's ops handed to
//  python's hooks object with a run(patches=None) that does it, when the hook chooses (before the
//  step ends): doc/simulator/step_hooks.md

#include "damn/amr/time_refinement.hpp"

#include <nanobind/nanobind.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace plamn::python3
{
namespace nb = nanobind;

// what the runs handed out share with their step: whether it is still going, how many are left
struct StepRuns
{
    bool alive          = true;
    std::size_t pending = 0;
};

// ops' own, through hooks' method of the op's name if it has one. hooks: borrowed for the step
//  (a plain pointer: nanobind's types are hidden, the stepper's are not)
template<typename Ops>
struct PyStepOps
{
    Ops& ops;
    PyObject* hooks;
    std::shared_ptr<StepRuns> runs;

    double bound(std::size_t const ln, auto const& cfl) { return ops.bound(ln, cfl); }
    void advance(int ln, damn::amr::Step const& step);
    void prepare_step(int const ln, double const t)
    {
        hook_("prepare_step", [o = &ops, ln, t] { o->prepare_step(ln, t); }, ln, t);
    }
    void first_step(int const ln, double const t, double const ct, double const cdt)
    {
        hook_(
            "first_step", [o = &ops, ln, t, ct, cdt] { o->first_step(ln, t, ct, cdt); }, ln, t, ct,
            cdt);
    }
    void last_step(int const ln)
    {
        hook_("last_step", [o = &ops, ln] { o->last_step(ln); }, ln);
    }
    void synchronize(int const ln, double const t)
    {
        hook_("synchronize", [o = &ops, ln, t] { o->synchronize(ln, t); }, ln, t);
    }
    void after_step(int const ln, double const t, bool const last)
    {
        hook_("after_step", [o = &ops, ln, t, last] { o->after_step(ln, t, last); }, ln, t, last);
    }

private:
    void hook_(char const* name, auto run, auto const&... args);
};

// step as a dict: t, dt, coarse_t, coarse_dt, first, last, substep
nb::dict step_dict(damn::amr::Step const& step);



template<typename Ops>
void PyStepOps<Ops>::advance(int const ln, damn::amr::Step const& step)
{
    hook_("advance", [o = &ops, ln, step] { o->advance(ln, step); }, ln, step_dict(step));
}

template<typename Ops>
void PyStepOps<Ops>::hook_(char const* const name, auto run, auto const&... args)
{
    auto const py = nb::borrow<nb::object>(hooks);
    if (!nb::hasattr(py, name))
        return run();
    auto done = std::make_shared<bool>(false);
    ++runs->pending;
    auto const fn = nb::cpp_function(
        [run, done, runs = runs, op = std::string{name}](nb::object const& patches) {
            if (!runs->alive)
                throw std::runtime_error("plamn step hooks: " + op + "'s run() after its step");
            if (*done)
                throw std::runtime_error("plamn step hooks: " + op + "'s run() twice");
            if (!patches.is_none())
                throw std::runtime_error("plamn step hooks: " + op
                                         + "'s run(patches): a level's patches only, not yet");
            *done = true;
            --runs->pending;
            run();
        },
        nb::arg("patches") = nb::none());
    py.attr(name)(args..., fn);
}

inline nb::dict step_dict(damn::amr::Step const& step)
{
    nb::dict d;
    d["t"]         = step.t;
    d["dt"]        = step.dt;
    d["coarse_t"]  = step.coarse_t;
    d["coarse_dt"] = step.coarse_dt;
    d["first"]     = step.first;
    d["last"]      = step.last;
    d["substep"]   = step.substep;
    return d;
}

// sim.advance() with hooks: every run handed out done by the step's end, else it throws
template<typename Sim>
double advance_with(Sim& sim, nb::object const& hooks)
{
    auto runs     = std::make_shared<StepRuns>();
    auto const dt = sim.advance([&](auto& ops) {
        return PyStepOps<std::remove_reference_t<decltype(ops)>>{ops, hooks.ptr(), runs};
    });
    runs->alive   = false;
    if (runs->pending > 0)
        throw std::runtime_error("plamn step hooks: " + std::to_string(runs->pending)
                                 + " op(s) handed to a hook never run");
    return dt;
}

} // namespace plamn::python3

#endif /*PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP*/
