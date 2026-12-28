// bind_lin_prob_sys - the Python binding of linear systems driven by white noise
//
// The initial set of reach and simulate_random is a ProbZonotope.
//
// Syntax:
//           sys = cora.dynamics.LinProbSys(A, B, C)
//
// See also: cora/dynamics/lin_prob_sys/lin_prob_sys.h, bindings.h

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the Python binding.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/lin_prob_sys/algorithms/exact_noise.h"
#include "cora/dynamics/lin_prob_sys/algorithms/prob_standard.h"
#include "cora/dynamics/lin_prob_sys/lin_prob_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <variant>

using namespace cora;
using namespace cora::python;
using namespace cora::sets;
using namespace cora::dynamics;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A LinProbSys from Python arrays.
auto aux_from_arrays(const py::object &A, const py::object &B, const py::object &C) {
    const auto opt = [](const py::object &o, const char *what) {
        return o.is_none() ? std::optional<Tensor>() : std::optional<Tensor>(matrix_of(o, what));
    };
    return LinProbSys(matrix_of(A, "A"), opt(B, "B"), opt(C, "C"));
}

/// The options Alg of a call from its keywords.
template <class Alg>
Alg aux_options(const py::kwargs &kwargs) {
    py::dict rest;
    for (const auto &item : kwargs) {
        rest[item.first] = item.second;
    }
    const Alg alg = fill_checked(Alg{}, rest);
    refuse_leftovers(rest, field_names<Alg>());
    return alg;
}

/// The generator of a call: the keyword rng, or a fresh one.
cora::Rng aux_rng(const py::kwargs &kwargs) {
    return kwargs.contains("rng") && !kwargs["rng"].is_none() ? py::cast<cora::Rng>(kwargs["rng"])
                                                              : cora::Rng(kSeed);
}

/// The sampling step of a call: the keyword time_step, or 0.
alg::ExactNoise aux_noise(const py::kwargs &kwargs) {
    return {.time_step =
                kwargs.contains("time_step") ? py::cast<double>(kwargs["time_step"]) : 0.0};
}

/// LinProbSys `simulate` for Python.
auto aux_simulate(const LinProbSys &sys, const py::args &args, const py::kwargs &kwargs) {
    const auto problem = problem_alone<SimulationProblem>(args, kwargs, {"time_step", "rng"});
    cora::Rng rng = aux_rng(kwargs);
    return sys.simulate(problem, aux_noise(kwargs), rng);
}

/// LinProbSys `simulate_random` for Python.
auto aux_simulate_random(const LinProbSys &sys, const py::args &args, const py::kwargs &kwargs) {
    const auto problem = problem_alone<ReachProblem<ProbZonotope>>(
        args, kwargs, {"num_samples", "time_step", "rng"});
    cora::Rng rng = aux_rng(kwargs);
    return sys.simulate_random(problem, py::cast<int64_t>(required(kwargs, "num_samples")),
                               aux_noise(kwargs), rng);
}

/// LinProbSys `reach` for Python.
auto aux_reach(const py::object &self, const py::args &args, const py::kwargs &kwargs) {
    const LinProbSys &sys = py::cast<const LinProbSys &>(self);
    return run_with_kwargs<ReachProblem<ProbZonotope>, std::variant<alg::ProbStandard>>(
        self, "reach", args, kwargs, {},
        [&](const ReachProblem<ProbZonotope> &p, const std::variant<alg::ProbStandard> &a) {
            return py::cast(sys.reach(p, std::get<alg::ProbStandard>(a)));
        });
}

/// LinProbSys `init_reach` for Python.
auto aux_init_reach(const LinProbSys &sys, const ProbZonotope &R0, const std::optional<Zonotope> &U,
                    const py::kwargs &kwargs) {
    return sys.init_reach(R0, U, aux_options<alg::ProbStandard>(kwargs));
}

/// LinProbSys `post` for Python.
auto aux_post(const LinProbSys &sys, const ProbStep &step, const std::optional<Zonotope> &U,
              const py::kwargs &kwargs) {
    return sys.post(step, U, aux_options<alg::ProbStandard>(kwargs));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_lin_prob_sys(py::module_ &m) {
    py::class_<ProbStep>(m, "ProbStep", docs::ProbStep)
        .def_readonly("time_interval", &ProbStep::time_interval, docs::ProbStep_time_interval)
        .def_readonly("time_point", &ProbStep::time_point, docs::ProbStep_time_point);
    py::class_<LinProbSys, ContDynamics> cls(m, "LinProbSys", docs::LinProbSys);


    // Construction --------------------------------------------------------------------------------

    cls.def(py::init(&aux_from_arrays), py::arg("A"), py::arg("B") = py::none(),
            py::arg("C") = py::none(), docs::LinProbSys_LinProbSys);


    // Basic ---------------------------------------------------------------------------------------

    cls.def_property_readonly(
           "A", [](const LinProbSys &s) { return matrix(s.A()); }, docs::LinProbSys_A)
        .def_property_readonly(
            "B", [](const LinProbSys &s) { return optional_values(s.B()); }, docs::LinProbSys_B)
        .def_property_readonly(
            "C", [](const LinProbSys &s) { return matrix(s.C()); }, docs::LinProbSys_C);


    // Operations ----------------------------------------------------------------------------------

    cls.def("linear_sys", &LinProbSys::linear_sys, docs::LinProbSys_linear_sys)
        .def(
            "noise_covariance",
            [](const LinProbSys &s, double t) { return matrix(s.noise_covariance(t)); },
            py::arg("t"), docs::LinProbSys_noise_covariance);


    // Simulation ----------------------------------------------------------------------------------

    cls.def("simulate", &aux_simulate, docs::LinProbSys_simulate)
        .def("simulate_random", &aux_simulate_random,
             docs::LinProbSys_simulate_random_ReachProblemProbZonotope_int64t_ExactNoise_Rng);


    // Reachability --------------------------------------------------------------------------------

    cls.def("init_reach", &aux_init_reach, py::arg("R0"), py::arg("U") = py::none(),
            docs::LinProbSys_init_reach)
        .def("post", &aux_post, py::arg("step"), py::arg("U") = py::none(), docs::LinProbSys_post)
        .def("reach", &aux_reach,
             docs::LinProbSys_reach_ReachProblemProbZonotope_ReachOfLinProbSysProbZonotope);
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
