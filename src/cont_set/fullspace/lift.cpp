// lift - the whole space in a space of more dimensions
//
// The new dimensions are unbounded, as the old ones: the result is R^N. The positions dims are
// checked (Interval::lift does the same) and not used otherwise.
//
// Syntax:
//           R = F.lift(N, dims);
//
// Inputs:
//           F - the whole space of dimension n
//           N - the dimension of the space, N >= n
//           dims - the coordinates (0-based) of the n dimensions of F in the larger space, n
//             entries
//
// Outputs:
//           R - the whole space of N dimensions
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
