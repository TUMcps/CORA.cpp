// exact - the "exact" algorithm of LinearSys::simulate
//
// The exact solution of x' = A x + B u for a constant input by the matrix exponential, sampled
// every time_step or, without it, every max_step (dense output, which plots smoothly). Choose it to
// simulate a linear system: it has no integration error.
//
// Syntax:
//           sys.simulate(problem, alg::Exact{});
//           sys.simulate(problem, alg::Exact{.time_step = 0.01});
//
// Options:
//           time_step - the sampling step; 0 or positive and finite; default: 0, every max_step
//           max_step - the step of the dense output, used without time_step; default: 1e-3
//
// See also: linear_sys.h, runge_kutta4.h
//
// References: none (the matrix exponential solution is textbook knowledge)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/simulate.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The exact solution of a linear system, sampled every time_step or, at 0, every max_step.
struct Exact {
    double time_step = 0;   ///< the sampling step; 0: every max_step
    double max_step = 1e-3; ///< the step of the dense output, used without time_step

    /// The name of the algorithm, "exact".
    static constexpr const char *name = "exact";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Exact";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Exact";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &Exact::time_step, options::sampling_step),
            field("max_step", &Exact::max_step,
                  options::time_step.but({.doc = "the step of the dense output, used without "
                                                 "time_step"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
