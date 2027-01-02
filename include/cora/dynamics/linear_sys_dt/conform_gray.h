// conform_gray - grey-box conformance of a discrete-time system: its parameters, then its sets
//
// Moves parameters p of the problem of conform, by default the centers of R0 and U, and returns the
// conformant sets of the white-box synthesis at the best p. "graySim" takes the cost of that
// synthesis at p (both at once); "graySeq" and "grayLS" first fit the centers to the outputs of the
// nominal run, by the largest and by the root mean square deviation over the realizations, then
// synthesize once [1]. A compass search (no derivatives) finds a local minimum within
// p0 -+ cp_lim; CORA uses fmincon. For parameters of the system use conf_synth_gray.
//
// Syntax:
//           ConformGrayResult r = conform_gray(sys, test_suite, problem);
//           ConformGrayResult r = conform_gray(sys, test_suite, problem, options, alg);
//
// Inputs:
//           sys - a LinearSysDT or NonlinearSysDT
//           test_suite - the test cases
//           problem - the sets and t_final of conform
//           options - type "graySim", "graySeq" or "grayLS"; p0 and set_p, both or neither;
//             cp_lim and max_evaluations
//           alg - the conformance algorithm; optional, default: alg::ConformWhite
//
// Outputs:
//           r - the parameters p, the conformant sets and cost, and the evaluations
//
// See also: conf_synth_gray.h
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5), 2026.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow
// CORA: contDynamics/@contDynamics/private/priv_conform_gray.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform.h"
#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"

#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The parameters of conform_gray.
struct ConformGrayOptions {
    /// "graySim" (parameters and sets at once), "graySeq" or "grayLS" (the parameters first).
    std::string type = "graySim";
    /// The start of the parameters; none: the centers of R0 and of U.
    std::optional<std::vector<double>> p0 = std::nullopt;
    /// The problem of the parameters p; none: the centers of R0 and U set to p.
    std::function<ReachProblem<>(const std::vector<double> &p, const ReachProblem<> &problem)>
        set_p = nullptr;
    /// The parameters stay within p0 -+ cp_lim.
    double cp_lim = std::numeric_limits<double>::infinity();
    /// The most evaluations of the cost.
    int max_evaluations = 1000;
};

/// The result of conform_gray.
struct ConformGrayResult {
    std::vector<double> p; ///< the parameters
    ConformResult result;  ///< the conformant sets and cost at p
    int evaluations = 0;   ///< the evaluations of the search
};

/// The grey-box conformance of a linear discrete-time system.
ConformGrayResult conform_gray(const LinearSysDT &sys, const Trajectory &test_suite,
                               const ReachProblem<> &problem,
                               const ConformGrayOptions &options = {},
                               const alg::Conform &alg = alg::ConformWhite{});

/// The same for a nonlinear discrete-time system.
ConformGrayResult conform_gray(const NonlinearSysDT &sys, const Trajectory &test_suite,
                               const ReachProblem<> &problem,
                               const ConformGrayOptions &options = {},
                               const alg::Conform &alg = alg::ConformWhite{});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
