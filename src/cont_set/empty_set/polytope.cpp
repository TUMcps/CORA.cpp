// polytope - the empty set as a polytope, as CORA's emptySet.polytope
//
// Syntax:
//           Polytope P(E);
//           // CORA: P = polytope(E)
//
// Inputs:
//           E - the empty set of n dimensions
//
// Outputs:
//           P - Polytope::empty(n)
//
// See also: Polytope::empty

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/empty_set/empty_set.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope::Polytope(const EmptySet &E) : Polytope(Polytope::empty(E.dim())) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
