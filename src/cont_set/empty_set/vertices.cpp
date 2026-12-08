// vertices - the vertices of the empty set, as CORA's emptySet.vertices_
//
// Syntax:
//           V = E.vertices();
//
// Inputs:
//           -
//
// Outputs:
//           V - no polygon: the set has no vertex (CORA: zeros(n, 0))
//
// See also: vertices_3d, Interval::vertices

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

std::vector<Outline> EmptySet::vertices_impl() const { return {}; }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
