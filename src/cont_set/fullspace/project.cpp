// project - the projection of the whole space, as CORA's fullspace.project
//
// A repeated entry gives an enclosure, as in CORA (the image is a diagonal). CORA refuses R^0
// with Error::not_supported; here every dims is out of range in R^0 (Error::wrong_value).
//
// Syntax:
//           Set P = F.project(dims);
//
// Inputs:
//           dims - the dimensions to keep, 0-based (checked by ContSet::project)
//
// Outputs:
//           P - the whole space with one dimension per entry of dims
//
// See also: lift, EmptySet::project

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/cont_set/set.h"

#include <cstdint>
#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Set Fullspace::project_impl(const std::vector<int64_t> &dims) const {
    // 1. fewer dimensions
    return Fullspace(static_cast<int64_t>(dims.size()));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
