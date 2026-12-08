// cart_prod - the product of two constraint systems, each on its own factors
//
// The factors of P come after those of the first system: the result has p + p2 factors, the
// monomials of S have exponent 0 in the factors of P and the other way round. The coefficient
// matrix is block diagonal and the right-hand sides are stacked.
//
// Syntax:
//           R = S.cart_prod(P);
//
// Inputs:
//           S - a constraint system on p factors, m rows and q monomials
//           P - a constraint system on p2 factors, m2 rows and q2 monomials
//
// Outputs:
//           R - the system with m + m2 rows and q + q2 monomials on p + p2 factors
//
// See also: and_rows, copies

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/CartProd.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_level_set/private/priv_diag.h"
#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/global/tensor/tensor.h"


namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::cart_prod(const PolyLevelSet &P) const {
    // 1. the block system
    return {priv_diag(A_, P.A_), Tensor::concat({b_, P.b_}, 0),
            priv_block_exponents(R_, p_, P.R_, P.p_), p_ + P.p_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
