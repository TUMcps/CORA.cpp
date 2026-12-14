// runge_kutta4 - the Runge-Kutta algorithm of NonlinearSys::simulate
//
// The classical Runge-Kutta method of order 4 with integration steps of at most max_step. Without
// time_step the trajectory holds every integration step (dense output, as ode45 of MATLAB), which
// plots smoothly; with it, the states at the multiples of time_step, for the solution at fixed
// times. It has no error bound.
//
// Syntax:
//           sys.simulate(problem, alg::RungeKutta4{});
//           sys.simulate(problem, alg::RungeKutta4{.time_step = 0.01});
//
// Options:
//           time_step - the sampling step; 0 or positive and finite; default: 0, every step
//           max_step - the largest integration step; positive and finite; default: 1e-3
//
// See also: nonlinear_sys.h, exact.h
//
// References: none (the method is textbook knowledge)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@nonlinearSys/simulate.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The classical Runge-Kutta method with steps of at most max_step, sampled every time_step or, at
/// 0, at every step.
struct RungeKutta4 {
    double time_step = 0;   ///< the sampling step; 0: every integration step
    double max_step = 1e-3; ///< the largest integration step

    /// The name of the algorithm, "runge_kutta4".
    static constexpr const char *name = "runge_kutta4";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RungeKutta4";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RungeKutta4";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &RungeKutta4::time_step, options::sampling_step),
            field("max_step", &RungeKutta4::max_step,
                  options::time_step.but({.doc = "the largest integration step"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
