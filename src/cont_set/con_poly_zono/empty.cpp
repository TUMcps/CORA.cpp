// empty - the empty of ConPolyZono
//
// Syntax:
//           res = ConPolyZono::empty(n);
//
// Inputs:
//           n - a int64_t
//
// Outputs:
//           res - a CORA_FROM_NUMBERS ConPolyZono
//
// See also: con_poly_zono

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of ConPolyZono, split from con_poly_zono.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_poly_zono/private/priv.h"
#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// the row 0 = 1 of no monomial
CORA_FROM_NUMBERS ConPolyZono ConPolyZono::empty(int64_t n) {
    // 1. the origin as the center
    const Tensor c = Tensor::zeros({n});
    // 2. the set with the row 0 = 1 of no monomial
    return priv_set(c, c.zeros_like({0, n}), c.zeros_like({0, n}), {},
                    PolyLevelSet(c.zeros_like({1, 0}), c.ones_like({1}), {}, 0));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
