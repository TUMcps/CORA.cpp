// project - the projection of the empty set onto some of its dimensions
//
// Syntax:
//           R = E.project(dims);
//
// Inputs:
//           E - the empty set of dimension n
//           dims - the dimensions to keep, 0-based (checked by ContSet::project)
//
// Outputs:
//           R - the empty set with one dimension per entry of dims
//
// See also: lift, Interval::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/cont_set/set.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set EmptySet::project_impl(const std::vector<int64_t> &dims) const {
    // 1. fewer dimensions
    return EmptySet(static_cast<int64_t>(dims.size()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
