// bind_problems - the Python binding of problems
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   30-November-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/python/bindings/bindings.h"

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat


// ===========================================  MAIN  =========================================== //

void bind_problems(py::module_ &m) {
    // the reachable sets of every system, with the times of an adaptive step size
    py::class_<ReachSet<>>(m, "ReachSet", "The reachable sets: lists of zonotopes.")
        .def(py::init([](std::vector<Zonotope> time_interval, std::vector<Zonotope> time_point,
                         double time_step, std::vector<double> time) {
                 // the reachable sets and their step
                 return ReachSet<>{std::move(time_interval), std::move(time_point), time_step,
                                   std::move(time)};
             }),
             py::arg("time_interval") = std::vector<Zonotope>(),
             py::arg("time_point") = std::vector<Zonotope>(), py::arg("time_step") = 0.0,
             py::arg("time") = std::vector<double>())
        .def_readonly("time_step", &ReachSet<>::time_step,
                      "the step between the sets; 0 if unknown")
        .def_readonly("time", &ReachSet<>::time,
                      "the step times t_0, ..., t_K of an adaptive step size; empty otherwise")
        // the sets over the steps and at their ends
        .def_readonly(
            "time_interval", &ReachSet<>::time_interval,
            "time_interval[k] over [k*time_step, (k+1)*time_step]; empty in discrete time")
        .def_readonly("time_point", &ReachSet<>::time_point, "time_point[k] at k*time_step")
        // what only some systems say
        .def_readonly("error", &ReachSet<>::error,
                      "the linearization error of each time point (NonlinearSysDT); else empty")
        .def_readonly("algebraic", &ReachSet<>::algebraic,
                      "the algebraic variables over each step (NonlinDASys); else empty");

    // the problem of reach and conform
    py::class_<ReachProblem<>>(m, "ReachProblem",
                               "What reach and conform are asked (CORA's params).")
        .def(py::init(&reach_problem), py::arg("initial_set") = py::none(),
             py::arg("input_set") = py::none(), py::arg("disturbance_set") = py::none(),
             py::arg("noise_set") = py::none(), py::arg("input") = py::none(),
             py::arg("t_final") = 0.0, "R0, U, W, V, the nominal input and the horizon")
        // the sets, then the nominal input and the times
        .def_readonly("initial_set", &ReachProblem<>::initial_set, "The initial set X0")
        .def_readonly("input_set", &ReachProblem<>::input_set, "The input set U, or None")
        .def_readonly("disturbance_set", &ReachProblem<>::disturbance_set, "W, or None")
        .def_readonly("noise_set", &ReachProblem<>::noise_set, "V, or None")
        // the nominal input and the times, with the values the system uses when they are absent
        .def_property_readonly(
            "input", [](const ReachProblem<> &p) { return optional_values(p.input); },
            "The nominal input (m) or one row per step, or None")
        .def_property_readonly(
            "y0_guess", [](const ReachProblem<> &p) { return optional_values(p.y0_guess); },
            "The guess of the algebraic variables, or None")
        .def_readonly("t_start", &ReachProblem<>::t_start, "The start time")
        .def_readonly("t_final", &ReachProblem<>::t_final, "The final time");

    py::class_<Falsification>(m, "Falsification", "A trajectory that violates a specification.")
        .def_property_readonly(
            "x0", [](const Falsification &f) { return values(f.x0.squeeze(-1)); },
            "the state at time 0")
        .def_readonly("time", &Falsification::time, "the time it is violated");

    py::class_<VerifyResult>(m, "VerifyResult", "The outcome of verify.")
        .def_readonly("verified", &VerifyResult::verified,
                      "True if the specification holds on the whole horizon")
        .def_readonly("computation_time", &VerifyResult::computation_time, "seconds spent")
        // the fields of the verification result
        .def_readonly("iterations", &VerifyResult::iterations, "passes of the adaptive loop")
        .def_readonly("time_step", &VerifyResult::time_step, "step size of the last pass")
        .def_readonly("num_steps", &VerifyResult::num_steps, "number of steps of the last pass")
        .def_readonly("falsification", &VerifyResult::falsification, "a Falsification, or None");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
