// vol_min_a - the observer VolMinA of LinearSysDT::observe
//
// VolMin-A [2]: the strips one by one, the gain of least volume bound of Alamo et al.
// (intersect_strip "alamo-volume", a linear program over the subsets of the generators: for few
// generators in few dimensions).
//
// Syntax:
//           R = sys.observe(problem, alg::VolMinA{});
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
// CORA: contDynamics/@linearSysDT/private/priv_observe_volMinA.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// VolMin-A [2]: the strips one by one, the gain of least volume bound of Alamo et al.
/// (intersect_strip "alamo-volume", a linear program over the subsets of the generators: for few
/// generators in few dimensions).
struct VolMinA {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "vol_min_a".
    static constexpr const char *name = "vol_min_a";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "VolMinA";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::VolMinA";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &VolMinA::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
