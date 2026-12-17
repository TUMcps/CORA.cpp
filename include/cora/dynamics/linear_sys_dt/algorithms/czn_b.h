// czn_b - the observer CznB of LinearSysDT::observe
//
// CZN-B [2]: all strips at once by the Kalman-like gain of the generators of the prediction.
//
// Syntax:
//           R = sys.observe(problem, alg::CznB{});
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
//    [2] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: A new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_CZN_B.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// CZN-B [2]: all strips at once by the Kalman-like gain of the generators of the prediction.
struct CznB {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "czn_b".
    static constexpr const char *name = "czn_b";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "CznB";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::CznB";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &CznB::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
