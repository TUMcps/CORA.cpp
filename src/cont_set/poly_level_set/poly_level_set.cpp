// poly_level_set - the class of polynomial equality constraints on factors
//
//           P = { x in [-1, 1]^p | A mu_R(x) = b },  mu_R(x)_k = prod_i x_i^R[k][i]
//
// The rows A mu_R(x) = b on the box [-1, 1]^p: A (m, q) holds the coefficient of each of the q
// monomials in each of the m rows, R the exponents (one column of p entries per monomial) and b (m)
// the right-hand sides. It is the constraint of a constrained polynomial zonotope (ConPolyZono).
// The polynomial A mu_R(x) - b of the rows is a polynomial zonotope over the factors (lhs), which
// carries the operations on monomials; a point is tested by the level set of the rows (level_set).
// Not a ContSet: a set of factors, with no center, interval or plot.
//
// Syntax:
//           PolyLevelSet P(A, b, R, p);
//           PolyLevelSet P = PolyLevelSet::none(like, p);
//
// Inputs:
//           A - the coefficients of the monomials (m, q), one row per equation
//           b - the right-hand sides (m)
//           R - the exponents, one column of p entries for each of the q monomials
//           p - the number of factors
//           like - a tensor of the backend and dtype of the result
//
// Outputs:
//           P - the constraint system with the rows A mu_R(x) = b on p factors; the one without
//             rows
//
// See also: cora/cont_set/con_poly_zono/con_poly_zono.h, cora/cont_set/level_set/level_set.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   02-December-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: the constraints of conPolyZono (CORA's fields A, b and EC)
// CORALean: ContSet/PolyLevelSet/Float/PolyLevelSet.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/poly_level_set/poly_level_set.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyLevelSet::PolyLevelSet are wrong.
void aux_check_inputs(const Tensor &A_, const Tensor &b_, const Exponents &R_, int64_t p_) {
    if (!(A_.ndim() == 2 && b_.ndim() == 1 && b_.shape()[0] == A_.shape()[0] &&
          A_.shape()[1] == int64_t(R_.size()))) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  "PolyLevelSet: A (m, q), b (m) and one exponent column per column of A, "
                  "got A " +
                      shape_text(A_.shape()) + " and b " + shape_text(b_.shape()));
    }
    for (const std::vector<int> &col : R_) {
        if (!(int64_t(col.size()) == p_)) {
            CORA_FAIL(Error::wrong_input_in_constructor,
                      "PolyLevelSet: every exponent column needs " + std::to_string(p_) +
                          " entries");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyLevelSet::PolyLevelSet(Tensor A, Tensor b, Exponents R, int64_t p)
    : A_(std::move(A)), b_(std::move(b)), R_(std::move(R)), p_(p) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A_, b_, R_, p_);
    }
}

PolyLevelSet PolyLevelSet::none(const Tensor &like, int64_t p) {
    // 1. no row
    return {like.zeros_like({0, 0}), like.zeros_like({0}), {}, p};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
