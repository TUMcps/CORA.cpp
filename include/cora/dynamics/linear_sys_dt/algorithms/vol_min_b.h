// vol_min_b - the observer VolMinB of LinearSysDT::observe
//
// VolMin-B [2]: the strips one by one, the least volume of Bravo et al. (intersect_strip "bravo").
//
// Syntax:
//           R = sys.observe(problem, alg::VolMinB{});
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
//    [2] J. M. Bravo, T. Alamo, E. F. Camacho. "Bounded error identification of systems with
//        time-varying parameters", IEEE TAC 51(7), 2006, pp. 1144-1150.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_volMinB.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// VolMin-B [2]: the strips one by one, the least volume of Bravo et al. (intersect_strip
/// "bravo").
struct VolMinB {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "vol_min_b".
    static constexpr const char *name = "vol_min_b";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "VolMinB";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::VolMinB";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &VolMinB::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
