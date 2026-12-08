// origin - the constrained polynomial zonotope {0}
//
// Center 0, no generators, no factors and no constraint.
//
// Syntax:
//           cPZ = ConPolyZono::origin(n);
//
// Inputs:
//           n - the dimension
//
// Outputs:
//           cPZ - the set {0} of dimension n
//
// See also: empty

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@conPolyZono/origin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS ConPolyZono ConPolyZono::origin(int64_t n) {
    // check inputs
    InputChecks checks;

    // 1. the origin as the center
    const Tensor c = Tensor::zeros({n});
    // 2. the set without generators
    return priv_set(c, c.zeros_like({0, n}), c.zeros_like({0, n}), {}, PolyLevelSet::none(c, 0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
