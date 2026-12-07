// cart_prod - the cart_prod of PolyLevelSet
//
// Syntax:
//           res = P.cart_prod(P);
//
// Inputs:
//           P - a PolyLevelSet
//
// Outputs:
//           res - a PolyLevelSet
//
// See also: poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of PolyLevelSet, split from poly_level_set.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_level_set/private/priv_diag.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/error.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::cart_prod(const PolyLevelSet &P) const {
    // 1. the block system
    return {priv_diag(A_, P.A_), Tensor::concat({b_, P.b_}, 0),
            priv_block_exponents(R_, p_, P.R_, P.p_), p_ + P.p_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
