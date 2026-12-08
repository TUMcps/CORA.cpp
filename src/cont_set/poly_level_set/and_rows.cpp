// and_rows - the rows of two constraint systems on the same factors, stacked
//
// The rows of P stand below those of the first system. Both systems read the same p factors and
// their monomials are kept side by side: the coefficient matrix is block diagonal, so a row of one
// system has no coefficient on the monomials of the other. The number of factors of P must be p
// (Error::wrong_input_in_constructor otherwise).
//
// Syntax:
//           R = S.and_rows(P);
//
// Inputs:
//           S - a constraint system on p factors, m rows and q monomials
//           P - a constraint system on the same p factors, m2 rows and q2 monomials
//
// Outputs:
//           R - the system with m + m2 rows and q + q2 monomials on p factors
//
// See also: cart_prod, poly_level_set

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: an operation on the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/Operations/And.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_level_set/private/priv_diag.h"
#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

PolyLevelSet PolyLevelSet::and_rows(const PolyLevelSet &P) const {
    // 1. the monomials of both, the rows of P below
    Exponents R = R_;
    // 2. both monomials
    R.insert(R.end(), P.R_.begin(), P.R_.end());
    // 3. the stacked system
    return {priv_diag(A_, P.A_), Tensor::concat({b_, P.b_}, 0), std::move(R), p_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
