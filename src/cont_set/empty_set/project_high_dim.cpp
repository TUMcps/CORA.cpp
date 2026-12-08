// project_high_dim - the empty set placed into a larger space, as CORA's emptySet.projectHighDim_
//
// Syntax:
//           EmptySet R = E.project_high_dim(N, proj);
//
// Inputs:
//           N - dimension of the space, N >= dim
//           proj - the N-dimensional coordinates (0-based) of the dim coordinates of E
//
// Outputs:
//           R - the empty set of N dimensions
//
// See also: lift, Interval::project_high_dim

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/projectHighDim_.m
// CORA: contSet/@contSet/projectHighDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/dimension_set.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

EmptySet EmptySet::project_high_dim(int64_t N, const std::vector<int64_t> &proj) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        detail::check_lift(dim(), N, proj, "project_high_dim");
    }

    // 1. more dimensions
    return EmptySet(N);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
