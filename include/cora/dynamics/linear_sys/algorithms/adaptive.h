// adaptive - the "adaptive" algorithm of LinearSys::reach
//
// The sets are as tight as asked: `error` bounds the Hausdorff distance of every output set to the
// exact one, and the algorithm chooses the step sizes and the reduction for it [1]. A step size is
// the horizon halved a number of times; a step whose error is too large is halved, one with room
// doubles the next. Choose it when the accuracy matters and not the time step. The products of the
// steps are rounded to nearest, so the result is not marked as proven.
//
// Syntax:
//           sys.reach(problem, alg::Adaptive{.error = 0.01});
//
// Options:
//           error - the largest error of an output set, as a Euclidean distance; positive;
//             default: 0.01
//
// See also: linear_sys.h, standard.h, reach_avoid_zonotope.h
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_adaptive.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The linear algorithm "adaptive": the steps and the reduction are tuned to an error bound.
struct Adaptive {
    double error = 0.01; ///< the largest error of an output set, a Euclidean distance

    /// The name of the algorithm, "adaptive".
    static constexpr const char *name = "adaptive";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Adaptive";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Adaptive";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("error", &Adaptive::error, options::positive()));
    }

    /// Raises if the horizon is not positive.
    void check(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The reachable set of the outputs, with the step times in `time`.
    ReachSet<> run(const LinearSys &sys, const ReachProblem<> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
