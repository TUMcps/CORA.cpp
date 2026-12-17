// eso_b - the observer EsoB of LinearSysDT::observe
//
// ESO-B [2]: the ellipsoid of Liu et al., X0, W and V ellipsoids.
//
// Syntax:
//           R = sys.observe(problem, alg::EsoB{});
//
// Options:
//           none
//
// See also: linear_observe.h, linear_sys_dt.h
//
// References:
//    [1] M. Althoff, J. J. Rath. "Comparison of set-based techniques for guaranteed state
//        estimation of linear disturbed systems", Automatica 130, 2021, 109662.
//    [2] Y. Liu, Y. Zhao, F. Wu. "Ellipsoidal state-bounding-based set-membership estimation for
//        linear system with unknown-but-bounded disturbances", IET CTA 10(4), 2016, pp. 431-442.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/private/priv_observe_ESO_B.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {

/// ESO-B [2]: the ellipsoid of Liu et al., X0, W and V ellipsoids.
struct EsoB {
    /// The name of the algorithm, "eso_b".
    static constexpr const char *name = "eso_b";
    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "EsoB";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::EsoB";

    /// The fields of the options: none.
    static constexpr auto fields() { return std::make_tuple(); }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
