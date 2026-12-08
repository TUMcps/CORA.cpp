// polytope - the whole space as a polytope
//
// Syntax:
//           P = F.polytope();
//
// Inputs:
//           F - the whole space of dimension n
//
// Outputs:
//           P - the polytope without constraints of dimension n, Polytope::inf(n)
//
// See also: Polytope::inf, Polytope::Polytope

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope Fullspace::polytope() const {
    // check inputs
    InputChecks checks;

    // 1. the polytope of the same dimension
    return Polytope::inf(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
