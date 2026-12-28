// conf_synth_gray - grey-box conformance synthesis of a discrete-time linear system
//
// Finds the parameters p of a system given by a function p -> LinearSysDT such that the cost of the
// conformance synthesis (LinearSysDT::conform) of a test suite is small, then returns that system
// and its conformant sets. The free parameters lie in [lb, ub]; a compass search (no derivatives)
// moves them from p0, scaled to [0, 1] each, and halves its step where no move improves. It finds a
// local minimum.
//
// Syntax:
//           ConfSynthGray r = conf_synth_gray(sys_of_p, test_suite, problem, p);
//           ConfSynthGray r = conf_synth_gray(sys_of_p, test_suite, problem, p, alg);
//
// Inputs:
//           sys_of_p - the system of the parameters p (all of them, free and fixed)
//           test_suite - the test cases
//           problem - the sets and t_final of conform
//           p - the parameters: the start p0, the free ones and their bounds
//           alg - the conformance algorithm; optional, default: alg::ConformWhite
//
// Outputs:
//           r - the parameters, the system, its conformant sets and the number of evaluations
//
// See also: LinearSysDT::conform
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@linearSysDT/confSynth_gray.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace cora::dynamics {

/// The parameters of a grey-box synthesis: all of them at the start, which are free, and their
/// bounds (one per free parameter).
struct GrayParameters {
    std::vector<double> p0;     ///< all parameters at the start
    std::vector<int64_t> free;  ///< the positions of the free ones
    std::vector<double> lb, ub; ///< the finite bounds of the free ones
    int max_evaluations = 1000; ///< the most syntheses
};

/// The result of conf_synth_gray.
struct ConfSynthGray {
    std::vector<double> p; ///< all parameters
    LinearSysDT sys;       ///< the system of p
    ConformResult result;  ///< its conformant sets and cost
    int evaluations = 0;   ///< the number of syntheses
};

/// The system of least conformance cost among those of the free parameters in their bounds.
ConfSynthGray
conf_synth_gray(const std::function<LinearSysDT(const std::vector<double> &)> &sys_of_p,
                const Trajectory &test_suite, const ReachProblem<> &problem,
                const GrayParameters &p, const alg::Conform &alg = alg::ConformWhite{});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
