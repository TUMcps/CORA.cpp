// vertices - the vertices of the whole plane
//
// The vertices of the interval (-Inf, Inf)^2. R^0 has no interval (Error::out_of_domain).
//
// Syntax:
//           V = F.vertices();
//
// Inputs:
//           F - the whole space of dimension 2
//
// Outputs:
//           V - the four corners (+-Inf, +-Inf)
//
// See also: vertices_3d, Interval::vertices

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/fullspace/fullspace.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<Outline> Fullspace::vertices_impl() const { return interval_impl().vertices(); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
