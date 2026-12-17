// f_rad_c - the observer FRadC of LinearSysDT::observe
//
// FRad-C [1]: the Luenberger recursion with the gain that minimizes the Frobenius radius of the
// next estimate, recomputed from its generators at every step.
//
// Syntax:
//           R = sys.observe(problem, alg::FRadC{});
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

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_FRadC.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// FRad-C [1]: the Luenberger recursion with the gain that minimizes the Frobenius radius of the
/// next estimate, recomputed from its generators at every step.
struct FRadC {
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "frad_c".
    static constexpr const char *name = "frad_c";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "FRadC";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::FRadC";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("zonotope_order", &FRadC::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
