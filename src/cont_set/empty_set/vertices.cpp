// vertices - the vertices of the empty set
//
// Syntax:
//           V = E.vertices();
//
// Inputs:
//           E - the empty set
//
// Outputs:
//           V - no outline: the set has no vertex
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
