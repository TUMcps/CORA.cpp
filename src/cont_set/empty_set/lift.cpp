// lift - the empty set placed into a higher-dimensional space, as CORA's emptySet.lift_
//
// Syntax:
//           EmptySet R = E.lift(N, dims);
//
// Inputs:
//           N - dimension of the space, N >= dim
//           dims - the N-dimensional coordinates (0-based) of the dim coordinates of E
//
// Outputs:
//           R - the empty set of N dimensions
//
// See also: project, Interval::lift

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::lift(int64_t N, const std::vector<int64_t> &dims) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_lift(dim(), N, dims);
    }

    // 1. the empty set of N dimensions
    return EmptySet(N);
}

Set EmptySet::lift_impl(int64_t N, const std::vector<int64_t> &proj) const { return lift(N, proj); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
