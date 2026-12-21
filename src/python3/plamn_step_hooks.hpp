#ifndef PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP
#define PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP

// Simulator.advance_with(hooks): a level 0 step as advance(), each of the stepper's ops handed to
//  python's hooks object with a run() that does it, when the hook chooses (before the step ends);
//  a hybrid level's advance's run(stages=fn): fn runs its stages: doc/simulator/step_hooks.md

#include "plamn/solver/hybrid/stages.hpp"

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

    // every run handed out done, else throws
    void check() const
    {
        if (pending > 0)
            throw std::runtime_error("plamn step hooks: " + std::to_string(pending)
                                     + " op(s) handed to a hook never run");
    }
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
        if (ln == 0) // level 0's last op: every run done before the stepper moves its time on
            runs->check();
    }

private:
    // run(stages): stages python's, none (staged: advance), else run()
    void hook_(char const* name, auto run, auto const&... args);
};

// a step's stages run by python's fn(stages): stages a namespace of the stage names (stages),
//  the level's clusters (clusters, a count), compute(stage, cluster) and exchange(stage), a stage
//  by its name or index; they throw after the step
struct PyStageDriver final : solver::hybrid::StageDriver
{
    explicit PyStageDriver(PyObject* const fn_)
        : fn{fn_}
    {
    }

    PyObject* fn; // borrowed for the step
    void drive(solver::hybrid::StageTable& stages) override;
};

// step as a dict: t, dt, coarse_t, coarse_dt, first, last, substep
nb::dict step_dict(damn::amr::Step const& step);



template<typename Ops>
void PyStepOps<Ops>::advance(int const ln, damn::amr::Step const& step)
{
    hook_(
        "advance",
        [o = &ops, ln, step](nb::object const& stages) {
            if (stages.is_none())
                return o->advance(ln, step);
            PyStageDriver driver{stages.ptr()};
            o->advance(ln, step, driver);
        },
        ln, step_dict(step));
}

inline void PyStageDriver::drive(solver::hybrid::StageTable& stages)
{
    using solver::hybrid::n_step_stages;
    using solver::hybrid::step_stage_names;
    auto alive       = std::make_shared<bool>(true);
    auto const index = [](nb::handle const k) -> std::size_t {
        if (nb::isinstance<nb::str>(k))
        {
            auto const name = nb::cast<std::string>(k);
            for (std::size_t i = 0; i < n_step_stages; ++i)
                if (step_stage_names[i] == name)
                    return i;
            throw std::runtime_error("plamn step stages: no stage " + name);
        }
        return nb::cast<std::size_t>(k);
    };
    auto const live = [alive] {
        if (!*alive)
            throw std::runtime_error("plamn step stages: used after their step");
    };
    nb::list names;
    for (auto const name : step_stage_names)
        names.append(nb::str(name.data(), name.size()));
    nb::list coupled;
    for (std::size_t c = 0; c < stages.clusters(); ++c)
        coupled.append(nb::bool_(stages.coupled(c)));
    auto const ns = nb::module_::import_("types").attr("SimpleNamespace")(
        nb::arg("stages") = names, nb::arg("clusters") = stages.clusters(),
        nb::arg("held") = stages.held(), nb::arg("coupled") = coupled,
        nb::arg("compute") = nb::cpp_function(
            [&stages, index, live](nb::handle const k, std::size_t const c) {
                live();
                stages.compute(index(k), c);
            },
            nb::arg("stage"), nb::arg("cluster")),
        nb::arg("ready") = nb::cpp_function(
            [&stages, index, live](nb::handle const k, std::size_t const c) {
                live();
                return stages.ready(index(k), c);
            },
            nb::arg("stage"), nb::arg("cluster")),
        nb::arg("exchange") = nb::cpp_function(
            [&stages, index, live](nb::handle const k) {
                live();
                stages.exchange(index(k));
            },
            nb::arg("stage")));
    try
    {
        nb::borrow<nb::object>(fn)(ns);
    }
    catch (...)
    {
        *alive = false;
        throw;
    }
    *alive = false;
}

template<typename Ops>
void PyStepOps<Ops>::hook_(char const* const name, auto run, auto const&... args)
{
    auto constexpr staged = std::is_invocable_v<decltype(run), nb::object const&>;
    auto const call       = [&run](nb::object const& stages) {
        if constexpr (staged)
            run(stages);
        else
            run();
    };
    auto const py = nb::borrow<nb::object>(hooks);
    if (!nb::hasattr(py, name))
        return call(nb::none());
    auto done = std::make_shared<bool>(false);
    ++runs->pending;
    auto const fn = nb::cpp_function(
        [run, done, runs = runs, op = std::string{name}](nb::object const& stages) {
            if (!runs->alive)
                throw std::runtime_error("plamn step hooks: " + op + "'s run() after its step");
            if (*done)
                throw std::runtime_error("plamn step hooks: " + op + "'s run() twice");
            if (!staged and !stages.is_none())
                throw std::runtime_error("plamn step hooks: " + op + "'s run() takes no stages");
            *done = true;
            --runs->pending;
            if constexpr (staged)
                run(stages);
            else
                run();
        },
        nb::arg("stages") = nb::none());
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
    auto runs = std::make_shared<StepRuns>();
    struct Ended // every exit, a throw's too: a run kept after its step refuses
    {
        StepRuns& runs;
        ~Ended() { runs.alive = false; }
    } const ended{*runs};
    auto const dt = sim.advance([&](auto& ops) {
        return PyStepOps<std::remove_reference_t<decltype(ops)>>{ops, hooks.ptr(), runs};
    });
    runs->check();
    return dt;
}

} // namespace plamn::python3

#endif /*PLAMN_PYTHON3_PLAMN_STEP_HOOKS_HPP*/
