// wrapping_free - the "wrapping_free" algorithm of LinearSys::reach
//
// The first step is enclosed once; every later step maps it forward, so that no wrapping of the
// sets accumulates, and the input solutions are accumulated as a box [1]. Choose it when the order
// of the sets must not grow with the horizon and a box for the input is accurate enough; it has no
// zonotope_order. It is faster than Standard for small systems, but its sets do not include the
// rounding errors and have no certificate. It propagates the set in its class (a Zonotope or a
// PolyZonotope).
//
// Syntax:
//           sys.reach(problem, alg::WrappingFree{.time_step = 0.01});
//           sys.reach(poly_problem, alg::WrappingFree{.time_step = 0.01});
//
// Options:
//           time_step - the step size, required; positive and finite; default: 0
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//
// See also: linear_sys.h, standard.h
//
// References:
//    [1] A. Girard, C. Le Guernic, O. Maler. "Efficient computation of reachable sets of linear
//        time-invariant systems with inputs", HSCC 2006, LNCS 3927, pp. 257-271.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_reach_wrappingfree.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <tuple>

namespace cora::dynamics {
class LinearSys;
}

namespace cora::dynamics::alg {
/// The operations the steps of WrappingFree apply to the set: the maps by e^{A dt} and by the
/// interval matrix of the curvature, the enclosure of the first step, and the sums with the
/// curvature, the input solutions and the constant input.
using WrappingFreeOperations =
    SetOperations<ops::HasLinearMap, ops::HasIntervalMatrixMap, ops::HasEnclose, ops::HasPlusSame,
                  ops::HasPlusZonotope>;

/// The linear algorithm "wrapping-free": the first step is enclosed once and mapped forward.
struct WrappingFree {
    double time_step = 0;  ///< the step size, required
    int taylor_terms = 10; ///< the order of the Taylor series of the curvature enlargement

    /// The name of the algorithm, "wrapping_free".
    static constexpr const char *name = "wrapping_free";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "WrappingFree";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::WrappingFree";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &WrappingFree::time_step, options::time_step),
            field("taylor_terms", &WrappingFree::taylor_terms, options::taylor_terms));
    }

    /// The steps of the algorithm on `sys` from the initial set (and the input set) of `problem`.
    /// The steps refer to `sys` and `problem`, which must outlive them.
    Steps<> start(const LinearSys &sys, const ReachProblem<> &problem) const;

    /// The same steps from a polynomial zonotope, which stays one.
    Steps<sets::PolyZonotope> start(const LinearSys &sys,
                                    const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
