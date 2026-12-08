// polytope - the empty set as a polytope
//
// Syntax:
//           P = E.polytope();
//
// Inputs:
//           E - the empty set of dimension n
//
// Outputs:
//           P - the empty polytope of dimension n, Polytope::empty(n)
//
// See also: Polytope::empty, Polytope::Polytope

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope EmptySet::polytope() const {
    // check inputs
    InputChecks checks;

    // 1. the polytope of the same dimension
    return Polytope::empty(n_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
