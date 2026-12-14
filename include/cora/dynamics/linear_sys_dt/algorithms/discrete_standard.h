// discrete_standard - the "standard" algorithm of LinearSysDT::reach
//
// The sets of x(k+1) = A x(k) + B u(k) + c + E w(k) by the recursion above, reduced to
// zonotope_order * n generators (Girard) after every step [1]. Choose it for every discrete-time
// linear system: it is the one algorithm. It propagates the set in its class (a Zonotope or a
// PolyZonotope, see DiscreteStandardOperations).
//
// Syntax:
//           sys.reach(problem, alg::DiscreteStandard{.zonotope_order = 20});
//           sys.reach(poly_problem, alg::DiscreteStandard{});
//
// Options:
//           zonotope_order - the sets are reduced to zonotope_order * n generators; >= 1; default:
//             50
//
// See also: linear_sys_dt.h, standard.h
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Reach set computation and control synthesis for
//        discrete-time dynamical systems with disturbances", Automatica 47(7), 2011, pp. 1414-1426.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/reach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/dynamics/dynamics/algorithms/set_operations.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <tuple>

namespace cora::dynamics {
class LinearSysDT;
}

namespace cora::dynamics::alg {
/// The operations the step of DiscreteStandard applies to the set: the map by A, the sums with
/// the inputs, the offset and the disturbance, and the reduction.
using DiscreteStandardOperations =
    SetOperations<ops::HasLinearMap, ops::HasPlusZonotope, ops::HasReduce>;

/// The linear discrete-time algorithm "standard": R(k+1) = A R(k) + B (U + u(k)) + c + E W, reduced
/// to zonotope_order * n generators (Girard) after every step.
struct DiscreteStandard {
    int zonotope_order = 50; ///< the sets are reduced to zonotope_order * n generators

    /// The name of the algorithm, "standard".
    static constexpr const char *name = "standard";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "DiscreteStandard";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::DiscreteStandard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &DiscreteStandard::zonotope_order, options::zonotope_order));
    }

    /// The reachable sets of `sys` for `problem`: the states at the sampling times.
    ReachSet<> run(const LinearSysDT &sys, const ReachProblem<> &problem) const;

    /// The same from a polynomial zonotope, which stays one through every step.
    ReachSet<sets::PolyZonotope> run(const LinearSysDT &sys,
                                     const ReachProblem<sets::PolyZonotope> &problem) const;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
