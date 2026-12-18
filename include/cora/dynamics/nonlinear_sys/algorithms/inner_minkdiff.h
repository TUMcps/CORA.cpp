// inner_minkdiff - the algorithm "inner_minkdiff" of NonlinearSys::reach, an inner approximation
//
// Each step linearizes the dynamics at the center of the box around the set (moved half a step
// along the flow). The set at the end of the step is the Minkowski difference of the solution of
// the affine system, a polytope, and the solution of the linearization error, a zonotope [1]: every
// state of the difference stays reachable whatever the error does. The set over the step is the
// convex hull of two such differences with the curvature of the step removed, a constrained
// zonotope. The initial set is a polytope; the sets at the step times are polytopes. The error is
// guessed as 1.1 times that of the step before and enlarged until it holds, as in "linearization".
// The input set is linearized at its center, the error is taken over all of it, and the states are
// reached with the center as the constant input. If the set at some step becomes empty the run
// stops there (completed is false). Choose it to show that states are reachable by a nonlinear
// system. CORA fixes error_order = 1 and intermediate_order = 100 at tensor_order 3.
//
// Syntax:
//           ReachSet<Set> R = sys.reach(problem, alg::InnerMinkdiff{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           tensor_order - 2: the remainder by the Hessian; 3: by the third derivatives; 2 or 3;
//             default: 2
//           error_order - tensor_order 3: the order of the set the Hessian maps; >= 1 (needed at
//             tensor_order 3); default: 0
//           intermediate_order - tensor_order 3: the order of the error set; >= 1 (needed at
//             tensor_order 3); default: 0
//
// See also: nonlinear_sys.h, linearization.h, inner.h
//
// References:
//    [1] M. Wetzlinger, A. Kulmburg, M. Althoff. "Inner approximations of reachable sets for
//        nonlinear systems using the Minkowski difference", IEEE Control Systems Letters, 2024.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@nonlinearSys/reachInner.m
// CORA: contDynamics/@nonlinearSys/private/priv_reachInnerMinkdiff.m
// CORA: contDynamics/@contDynamics/linReachInner.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"

#include <tuple>

namespace cora::dynamics {
class NonlinearSys;
}

namespace cora::dynamics::alg {
/// The algorithm "inner_minkdiff": each step is the Minkowski difference of the solution of the
/// linearized system and that of the linearization error, so that its states stay reachable.
struct InnerMinkdiff {
    double time_step = 0;       ///< the step size, required
    int tensor_order = 2;       ///< 2: the remainder by the Hessian; 3: by the third derivatives
    int error_order = 0;        ///< tensor_order 3: the order of the set the Hessian maps
    int intermediate_order = 0; ///< tensor_order 3: the order of the error set

    /// The name of the algorithm, "inner_minkdiff".
    static constexpr const char *name = "inner_minkdiff";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "InnerMinkdiff";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::InnerMinkdiff";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &InnerMinkdiff::time_step, options::time_step),
            field("tensor_order", &InnerMinkdiff::tensor_order, options::tensor_order),
            field("error_order", &InnerMinkdiff::error_order, options::error_order),
            field("intermediate_order", &InnerMinkdiff::intermediate_order,
                  options::intermediate_order));
    }

    /// Raises if the horizon is below one step or the input set does not fit the system.
    void check(const NonlinearSys &sys, const ReachProblem<sets::Polytope> &problem) const;

    /// The inner approximation at the step times (polytopes) and over the steps (constrained
    /// zonotopes).
    ReachSet<sets::Set> run(const NonlinearSys &sys,
                            const ReachProblem<sets::Polytope> &problem) const;
};

/// An algorithm of NonlinearSys::reach from a polytope: InnerMinkdiff, or one of one's own.
using InnerReachOf = AlgorithmOf<ReachSet<sets::Set>, NonlinearSys, ReachProblem<sets::Polytope>>;

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
