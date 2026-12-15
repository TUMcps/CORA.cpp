// vertices - the vertices of the means of a probabilistic zonotope
//
// The vertices of the zonotope of the means (Zonotope's vertices: in two dimensions the ordered
// outline); the covariance plays no part, as in CORA.
//
// Syntax:
//           V = P.vertices();
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//
// Outputs:
//           V - the vertices (p, n) of the zonotope of the means, one per row
//
// Guarantee: exact
//
// See also: polytope, mean

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor ProbZonotope::vertices() const {
    // check inputs
    InputChecks checks;

    // 1. result: the vertices of the means
    return Z_.vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
