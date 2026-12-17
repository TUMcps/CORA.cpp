// f_rad_a - the observer FRadA of LinearSysDT::observe
//
// FRad-A [2]: the strips of the outputs one by one, each by the gain of the least Frobenius radius
// (intersect_strip "alamo-FRad").
//
// Syntax:
//           R = sys.observe(problem, alg::FRadA{});
//
// Options:
//           zonotope_order - the estimates are reduced to zonotope_order * n generators (Girard);
//             >= 1; default: 20
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.
//    [2] T. Alamo, J. M. Bravo, E. F. Camacho. "Guaranteed state estimation by zonotopes",
//        Automatica 41(6), 2005, pp. 1035-1043.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadA.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// FRad-A [2]: the strips of the outputs one by one, each by the gain of the least Frobenius
/// radius (intersect_strip "alamo-FRad").
struct FRadA {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "frad_a".
    static constexpr const char *name = "frad_a";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "FRadA";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::FRadA";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &FRadA::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
