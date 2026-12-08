// project - the projection of the whole space onto some of its dimensions
//
// The result is the whole space with one dimension per entry of dims; a repeated entry gives the
// whole space too, an enclosure of the image, which is a diagonal. In R^0 every entry is out of
// range (Error::wrong_value).
//
// Syntax:
//           R = F.project(dims);
//
// Inputs:
//           F - the whole space of dimension n
//           dims - the dimensions to keep, 0-based (checked by ContSet::project)
//
// Outputs:
//           R - the whole space of dimension dims.size()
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
