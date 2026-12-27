// eso_d - the observer EsoD of LinearSysDT::observe
//
// ESO-D [1, 2]: a Luenberger observer whose error stays in an ellipsoid of fixed shape, weighed by
// the covariance of the error from
// the disturbance and the noise, and falling size; the estimates are the boxes
// of the ellipsoid. X0, W and V are ellipsoids.
//
// Syntax:
//           R = sys.observe(problem, alg::EsoD{});
//           R = sys.observe(problem, alg::EsoD{.gain = L});
//
// Options:
//           gain - the observer gain L (n, p) with A - L C stable; optional, default: the one of
//             least amplification of the disturbances, by a semidefinite program
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.
//    [2] J. J. Martinez, N. Loukkas, N. Meslem. "H-infinity set-membership observer design for
//        discrete-time LPV systems", International Journal of Control 93(10), 2020, pp. 2314-2325.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_D.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"
#include "cora/global/tensor/tensor.h"

#include <optional>
#include <tuple>

namespace cora::dynamics::alg {

/// ESO-D [2]: the boxes of an ellipsoid around a Luenberger observer, X0, W and V ellipsoids.
struct EsoD {
    std::optional<Tensor> gain = std::nullopt; ///< the observer gain L (n, p); none: computed

    /// The name of the algorithm, "eso_d".
    static constexpr const char *name = "eso_d";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "EsoD";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::EsoD";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() { return std::make_tuple(field("gain", &EsoD::gain)); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
