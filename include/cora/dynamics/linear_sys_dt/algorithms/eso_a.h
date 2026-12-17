// eso_a - the observer EsoA of LinearSysDT::observe
//
// ESO-A [2]: the ellipsoid of Gollamudi et al., X0, W and V ellipsoids.
//
// Syntax:
//           R = sys.observe(problem, alg::EsoA{});
//
// Options:
//           none
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.
//    [2] S. Gollamudi, S. Nagaraj, S. Kapoor, Y.-F. Huang. "Set-membership state estimation with
//        optimal bounding ellipsoids", ISITA 1996, pp. 262-265.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_A.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// ESO-A [2]: the ellipsoid of Gollamudi et al., X0, W and V ellipsoids.
struct EsoA {
    /// The name of the algorithm, "eso_a".
    static constexpr const char *name = "eso_a";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "EsoA";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::EsoA";

    /// The fields of the options: none.
    static constexpr auto fields() { return std::make_tuple(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
