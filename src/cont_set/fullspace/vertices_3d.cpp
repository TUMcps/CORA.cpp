// vertices_3d - the vertices of the whole space of three dimensions
//
// The vertices of the interval (-Inf, Inf)^3.
//
// Syntax:
//           V = F.vertices_3d();
//
// Inputs:
//           F - the whole space of dimension 3
//
// Outputs:
//           V - the eight corners (+-Inf, +-Inf, +-Inf)
//
// See also: vertices, Interval::vertices_3d

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> Fullspace::vertices_3d_impl() const {
    // 1. via the interval
    return interval_impl().vertices_3d();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
