// vertices_3d - the vertices of the empty set in space, as CORA's emptySet.vertices_
//
// Syntax:
//           V = E.vertices_3d();
//
// Inputs:
//           -
//
// Outputs:
//           V - no list of points: the set has no vertex
//
// See also: vertices, Interval::vertices_3d

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@emptySet/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/empty_set/empty_set.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::vector<std::vector<Point3>> EmptySet::vertices_3d_impl() const { return {}; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
