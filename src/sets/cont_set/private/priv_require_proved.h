// priv_require_proved - points that a checked program returns are proved to lie in their set
//
// See also: linprog

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"

namespace cora::sets {

/// How far from its set a coordinate of a point may lie that a checked program returns: this, or
/// that share of the coordinate if it is larger than one.
inline constexpr double kPointsProved = 1e-8; // NOLINT(tolerance): the accuracy of the solver

/// While the programs are checked (linprog_checked), fails unless proved() holds of the points that
/// are returned.
template <class Proved>
void priv_require_proved(const Proved &proved) {
    if (linprog_checked() && !proved()) {
        CORA_FAIL(Error::solver_issue, "the points are not proved to lie in the set");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
