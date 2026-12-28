// p_rad_d - the observer PRadD of LinearSysDT::observe
//
// PRad-D [1]: all strips at once by the gain (n, p).
//
// Syntax:
//           R = sys.observe(problem, alg::PRadD{});
//           R = sys.observe(problem, alg::PRadD{.gain = L});
//
// Options:
//           gain - the gain (n, p); optional, default: the one
//             of least P-radius, by a semidefinite program
//           zonotope_order - the estimates are reduced to zonotope_order * n generators (Girard);
//             >= 1; default: 20
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.

// Authors:       Claude Opus 5.5, Claude Opus 5.6
// Written:       17-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_PRadD.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <tuple>

namespace cora::dynamics::alg {

/// PRad-D [1]: all strips at once by the gain (n, p).
struct PRadD {
    std::optional<Tensor> gain = std::nullopt; ///< the gain (n, p) of all strips; none: computed
    int zonotope_order = 20; ///< the estimates are reduced to zonotope_order * n generators

    /// The name of the algorithm, "prad_d".
    static constexpr const char *name = "prad_d";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "PRadD";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::PRadD";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("gain", &PRadD::gain),
            field("zonotope_order", &PRadD::zonotope_order, options::zonotope_order));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
