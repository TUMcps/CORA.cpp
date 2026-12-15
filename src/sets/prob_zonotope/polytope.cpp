// polytope - the polytope of the means of a probabilistic zonotope
//
// The zonotope of the means as a polytope; the covariance plays no part, as in CORA.
//
// Syntax:
//           Q = P.polytope();
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//
// Outputs:
//           Q - the polytope of the zonotope of the means
//
// Guarantee: exact
//
// See also: vertices, mean

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/settings.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Polytope ProbZonotope::polytope() const {
    // check inputs
    InputChecks checks;

    // 1. result: the polytope of the means
    return Polytope(Z_);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
