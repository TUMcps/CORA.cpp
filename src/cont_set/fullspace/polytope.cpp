// polytope - the whole space as a polytope, as CORA's fullspace.polytope
//
// Syntax:
//           Polytope P(F);
//           // CORA: P = polytope(F)
//
// Inputs:
//           F - the whole space of n dimensions
//
// Outputs:
//           P - Polytope::inf(n)
//
// See also: Polytope::inf

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/fullspace/fullspace.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope::Polytope(const Fullspace &F) : Polytope(Polytope::inf(F.dim())) {}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
