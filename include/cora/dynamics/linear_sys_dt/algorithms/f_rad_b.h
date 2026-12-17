// f_rad_b - the observer FRadB of LinearSysDT::observe
//
// FRad-B [2]: all strips at once by the gain of Wang et al. (intersect_strip "wang-FRad").
//
// Syntax:
//           R = sys.observe(problem, alg::FRadB{});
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
//    [2] Y. Wang, V. Puig, G. Cembrano. "Set-membership approach and Kalman observer based on
//        zonotopes for discrete-time descriptor systems", Automatica 93, 2018, pp. 435-443.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadB.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// FRad-B [2]: all strips at once by the gain of Wang et al. (intersect_strip "wang-FRad").
struct FRadB {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "frad_b".
    static constexpr const char *name = "frad_b";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "FRadB";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::FRadB";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &FRadB::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
