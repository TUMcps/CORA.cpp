// vertices - points whose convex hull contains Taylor models
//
// The vertices of the polynomial zonotope of the models (PolyZonotope::vertices).
//
// Syntax:
//           Tensor V = Taylm::vertices(T);
//
// Inputs:
//           T - one model per coordinate, of the same variables
//
// Outputs:
//           V - points (p, n) whose convex hull contains the set
//
// Guarantee: outer
//
// See also: Taylm::poly_zonotope

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/vertices_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"

#include <vector>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Taylm::vertices(const std::vector<Taylm> &T) {
    // check inputs
    InputChecks checks;

    // 1. poly_zonotope checks the models
    checks.hand_over();
    // 2. the vertices of their set
    return poly_zonotope(T).vertices();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
