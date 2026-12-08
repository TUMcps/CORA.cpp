// reach_avoid_zonotope - the zonotope algorithm of LinearSys::verify, outer and inner
//
// Adaptive zonotope reachable sets with a bound on their error, refined until the outer and the
// inner approximation decide the specification [1]; it tunes itself and has no options. Choose it
// when a violation must be found as well as a proof: the inner approximation shows a violation.
//
// Syntax:
//           sys.verify(problem, specs, alg::ReachAvoidZonotope{});
//
// See also: linear_sys.h, reach_avoid_support_function.h
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <tuple>

namespace cora::dynamics::alg {
/// The verification algorithm "reachavoid:zonotope": adaptive zonotope reachable sets with a bound
/// on their error, refined until the outer and inner approximations decide; tunes itself.
struct ReachAvoidZonotope {
    /// The name of the algorithm, "reach_avoid_zonotope".
    static constexpr const char *name = "reach_avoid_zonotope";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "ReachAvoidZonotope";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::ReachAvoidZonotope";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::tuple<>(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
