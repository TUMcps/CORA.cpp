// reach_avoid_support_function - the support function algorithm of LinearSys::verify
//
// The support function of the affine solution along the directions of the specification halfspaces,
// with an adaptive step size [1]. Choose it for a specification that is a conjunction of
// halfspaces: it decides without the sets of the state space. It tunes itself; the options only
// choose the steps it tries. With powers of two the last step ends at t_final exactly, so that a
// violation there is found in one pass.
//
// Syntax:
//           sys.verify(problem, specs, alg::ReachAvoidSupportFunction{});
//
// Options:
//           steps - the number of steps of the first pass; >= 1; default: 128
//           shrink - the factor of the step size after a pass that does not decide; in (0, 1);
//             default: 0.25
//
// See also: linear_sys.h, reach_avoid_zonotope.h
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORALean: ContDynamics/LinearSys/Operations/VerifySupportFuncFloat.lean

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The verification algorithm "reachavoid:supportFunc": the support function of the affine solution
/// along the specification directions, with an adaptive step size; tunes itself.
struct ReachAvoidSupportFunction {
    int steps = 128;      ///< the number of steps of the first pass
    double shrink = 0.25; ///< the factor of the step size after a pass that does not decide

    /// The name of the algorithm, "reach_avoid_support_function".
    static constexpr const char *name = "reach_avoid_support_function";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ReachAvoidSupportFunction";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ReachAvoidSupportFunction";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("steps", &ReachAvoidSupportFunction::steps,
                  options::at_least(1).but({.doc = "the number of steps of the first pass"})),
            field("shrink", &ReachAvoidSupportFunction::shrink,
                  options::open_range(0.0, 1.0).but(
                      {.doc = "the factor of the step size after a pass that does not "
                              "decide"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
