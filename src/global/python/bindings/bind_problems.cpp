// bind_problems - the Python binding of problems
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sets of a list as Python objects of their own classes (a Set is any of the set types).
template <class S>
py::object sets_of(const std::vector<S> &sets) {
    if constexpr (std::is_same_v<S, Set>) {
        py::list out;
        for (const Set &s : sets) {
            out.append(object_of(s));
        }
        return out;
    } else {
        return py::cast(sets);
    }
}

/// The reachable sets and their step, as Python builds them.
template <class S>
ReachSet<S> aux_reach_set_from_sets(std::vector<S> time_interval, std::vector<S> time_point,
                                    double time_step, std::vector<double> time) {
    return ReachSet<S>{std::move(time_interval), std::move(time_point), time_step, std::move(time)};
}

/// ReachSet<S> as the Python class `name`: the same fields as in C++, for every set type S.
template <class S>
void bind_reach_set(py::module_ &m, const char *name, const char *doc) {

    py::class_<ReachSet<S>> c(m, name, doc);
    if constexpr (!std::is_same_v<S, Set>) {
        c.def(py::init(&aux_reach_set_from_sets<S>), py::arg("time_interval") = std::vector<S>(),
              py::arg("time_point") = std::vector<S>(), py::arg("time_step") = 0.0,
              py::arg("time") = std::vector<double>());
    }
    c.def_property_readonly(
         "time_interval", [](const ReachSet<S> &R) { return sets_of(R.time_interval); },
         "time_interval[k] over [k*time_step, (k+1)*time_step]; empty in discrete time")
        .def_property_readonly(
            "time_point", [](const ReachSet<S> &R) { return sets_of(R.time_point); },
            "time_point[k] at k*time_step")
        .def_readonly("time_step", &ReachSet<S>::time_step, docs::time_step)
        .def_readonly("time", &ReachSet<S>::time,
                      "the step times t_0, ..., t_K of an adaptive step size; empty otherwise")
        .def_readonly("error", &ReachSet<S>::error,
                      "the linearization error of each time point (NonlinearSysDT); else empty")
        .def_readonly("algebraic", &ReachSet<S>::algebraic,
                      "the algebraic variables over each step (NonlinDASys); else empty")
        .def_readonly("outer_time_point", &ReachSet<S>::outer_time_point,
                      "the outer approximation at the step times beside an inner one; else empty")
        .def_readonly("outer_time_interval", &ReachSet<S>::outer_time_interval,
                      "the outer approximation over each step beside an inner one; else empty")
        .def_readonly("proven", &ReachSet<S>::proven, docs::ReachSet_proven)
        .def_readonly("trusted", &ReachSet<S>::trusted, docs::ReachSet_trusted)
        .def_readonly("completed", &ReachSet<S>::completed,
                      "whether the horizon was reached (closed loop)")
        .def_readonly("violated", &ReachSet<S>::violated,
                      "whether a set violated the specification (closed loop)")
        .def_readonly("exploded", &ReachSet<S>::exploded,
                      "whether the sets grew without bound (closed loop)")
        .def_readonly("location", &ReachSet<S>::location, "The location, 0-based (hybrid)")
        .def_readonly("parent", &ReachSet<S>::parent, "The branch that jumped here, -1 none")
        .def_readonly("time_point_times", &ReachSet<S>::time_point_times,
                      "The times [lower, upper] of the time-point sets (hybrid)")
        .def_readonly("time_interval_times", &ReachSet<S>::time_interval_times,
                      "The times [lower, upper] of the time-interval sets (hybrid)")
        .def_readonly("algorithm", &ReachSet<S>::algorithm, docs::ReachSet_algorithm)
        .def_readonly("computing_time", &ReachSet<S>::computing_time,
                      docs::ReachSet_computing_time);
    def_display(c);
}

/// ReachProblem<S> as the Python class `name`: the same fields as in C++, the initial set of S.
template <class S>
void bind_reach_problem(py::module_ &m, const char *name, const char *doc) {
    py::class_<ReachProblem<S>>(m, name, doc)
        .def(py::init(&reach_problem<S>), py::arg("initial_set") = py::none(),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
             py::arg("t_final") = 0.0, "R0, U, W, V, the nominal input and the horizon")
        .def_readonly("initial_set", &ReachProblem<S>::initial_set, "The initial set X0")
        .def_readonly("input_set", &ReachProblem<S>::input_set, "The input set U, or None")
        .def_readonly("disturbance_set", &ReachProblem<S>::disturbance_set, "W, or None")
        .def_readonly("noise_set", &ReachProblem<S>::noise_set, "V, or None")
        .def_property_readonly(
            "input", [](const ReachProblem<S> &p) { return optional_values(p.input); },
            "The nominal input (m) or one row per step, or None")
        .def_property_readonly(
            "y0_guess", [](const ReachProblem<S> &p) { return optional_values(p.y0_guess); },
            "The guess of the algebraic variables, or None")
        .def_readonly("t_start", &ReachProblem<S>::t_start, "The start time")
        .def_readonly("t_final", &ReachProblem<S>::t_final, "The final time");
}

/// The result of verify and the loop that decided it.
void aux_bind_verify_result(py::module_ &m) {
    py::enum_<VerifyLoop>(m, "VerifyLoop", docs::VerifyLoop)
        .value("certified", VerifyLoop::certified, docs::VerifyLoop_certified)
        .def_property_readonly(
            "value", [](VerifyLoop loop) { return static_cast<int>(loop); },
            "The code of the loop.");
    py::class_<VerifyResult> cls(m, "VerifyResult", docs::VerifyResult);
    cls.def_readonly("verified", &VerifyResult::verified, docs::VerifyResult_verified)
        .def_readonly("computation_time", &VerifyResult::computation_time,
                      docs::VerifyResult_computation_time)
        .def_readonly("iterations", &VerifyResult::iterations, docs::VerifyResult_iterations)
        .def_readonly("time_step", &VerifyResult::time_step, docs::VerifyResult_time_step)
        .def_readonly("num_steps", &VerifyResult::num_steps, docs::VerifyResult_num_steps)
        .def_readonly("falsification", &VerifyResult::falsification,
                      docs::VerifyResult_falsification)
        .def_readonly("decided_by", &VerifyResult::decided_by, docs::VerifyResult_decided_by);
    def_no_truth_value(cls, "ask r.verified; if it is False, r.falsification tells a violation "
                            "from an open answer");
    def_display(cls);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_problems(py::module_ &m) {
    // Reach sets ----------------------------------------------------------------------------------

    bind_reach_set<Zonotope>(m, "ReachSet", "The reachable sets: lists of zonotopes.");
    bind_reach_set<PolyZonotope>(m, "ReachSetPolyZonotope",
                                 "The reachable sets: lists of polynomial zonotopes.");
    bind_reach_set<ProbZonotope>(m, "ReachSetProbZonotope",
                                 "The reachable laws: lists of probabilistic zonotopes.");
    bind_reach_set<Set>(m, "ReachSetSet", "The reachable sets of one visit of a location.");


    // ReachProblem --------------------------------------------------------------------------------

    bind_reach_problem<Zonotope>(m, "ReachProblem",
                                 "What reach and conform are asked (CORA's params).");
    bind_reach_problem<PolyZonotope>(
        m, "ReachProblemPolyZonotope",
        "What reach is asked from a polynomial zonotope, which the sets stay (CORA's params).");
    bind_reach_problem<ProbZonotope>(
        m, "ReachProblemProbZonotope",
        "What reach is asked from a probabilistic zonotope (LinProbSys; CORA's params).");
    bind_reach_problem<Polytope>(
        m, "ReachProblemPolytope",
        "What reach is asked from a polytope, for an inner approximation (CORA's params).");


    // Falsification -------------------------------------------------------------------------------

    py::class_<Falsification>(m, "Falsification", docs::Falsification)
        .def_property_readonly(
            "x0", [](const Falsification &f) { return values(f.x0.squeeze(-1)); },
            docs::Falsification_x0)
        .def_readonly("time", &Falsification::time, docs::Falsification_time)
        .def_property_readonly(
            "input", [](const Falsification &f) { return optional_values(f.input); },
            docs::Falsification_input);

    aux_bind_verify_result(m);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
