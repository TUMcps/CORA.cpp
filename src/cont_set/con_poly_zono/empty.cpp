// empty - the empty constrained polynomial zonotope
//
// The set has no generators and one constraint row of no monomial, the equation 0 = 1, which no
// point satisfies.
//
// Syntax:
//           cPZ = ConPolyZono::empty(n);
//
// Inputs:
//           n - the dimension
//
// Outputs:
//           cPZ - the empty set of dimension n
//
// See also: origin, representsa

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conPolyZono/empty.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// the row 0 = 1 of no monomial
CORA_FROM_NUMBERS ConPolyZono ConPolyZono::empty(int64_t n) {
    // check inputs
    InputChecks checks;

    // 1. the origin as the center
    const Tensor c = Tensor::zeros({n});
    // 2. the set with the row 0 = 1 of no monomial
    return priv_set(c, c.zeros_like({0, n}), c.zeros_like({0, n}), {},
                    PolyLevelSet(c.zeros_like({1, 0}), c.ones_like({1}), {}, 0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
