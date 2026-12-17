// hinf_g - the observer HinfG of LinearSysDT::observe
//
// Hinf-G [1]: the interval observer with the given gain L (n, p): the estimate of the Luenberger
// observer plus the box of every error term.
//
// Syntax:
//           R = sys.observe(problem, alg::HinfG{.gain = L});
//
// Options:
//           gain - the gain (n, p); CORA computes it by a semidefinite
//             program; required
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
// CORA: contDynamics/@linearSysDT/private/priv_observe_HinfG.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <tuple>

namespace cora::dynamics::alg {

/// Hinf-G [1]: the interval observer with the given gain L (n, p): the estimate of the Luenberger
/// observer plus the box of every error term.
struct HinfG {
    std::optional<Tensor> gain = std::nullopt; ///< the observer gain L (n, p)

    /// The name of the algorithm, "hinf_g".
    static constexpr const char *name = "hinf_g";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "HinfG";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::HinfG";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(field("gain", &HinfG::gain)); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
