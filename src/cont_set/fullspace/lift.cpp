// lift - the whole space in a space of higher dimension, as CORA's fullspace.lift_
//
// CORA does not check dims, CORA.cpp as Interval::lift.
//
// Syntax:
//           Fullspace R = F.lift(N, dims);
//
// Inputs:
//           N - the dimension of the new space, N >= n
//           dims - the position (0-based) of each dimension of F in it
//
// Outputs:
//           R - R^N: the new dimensions are unbounded, as the old ones already are
//
// See also: Interval::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Fullspace Fullspace::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_lift(dim(), N, dims);
    }

    // 1. the whole space
    return Fullspace(N);
}

Set Fullspace::lift_impl(int64_t N, const std::vector<int64_t> &proj) const {
    // 1. lift
    return lift(N, proj);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
