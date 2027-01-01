// matrix_map - the product of two matrix-valued polynomial zonotopes
//
// Both sets hold a matrix in their coordinates, column by column: pZ an n x k matrix, S a k x m
// matrix. With [c, G] the center and the dependent generators, the product has one generator per
// pair of them (those of pZ the slower index): the matrix product of the two, with the sum of the
// exponents. This is exact over the shared factors, and the sum over k runs from the last term to
// the first. The center is 0, since the pair of the centers is a generator of exponent 0. The
// independent generators are the pairs of GI of pZ with [c, G] of S, of both independent blocks,
// and of [c, G] of pZ with GI of S, in that order; a product of two independent factors is a new
// independent factor, so the result encloses (priv_pair_product). The order of the blocks differs
// from CORA's, which moves the constant to the center (docs/cora-differences.md).
//
// Syntax:
//           P = pZ.matrix_map(S, n, k, m);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n * k, an n x k matrix column by column
//           S - a polynomial zonotope of dimension k * m, a k x m matrix column by column
//           n - the number of rows of the first matrix, n >= 0
//           k - the number of columns of the first and rows of the second matrix, k >= 0
//           m - the number of columns of the second matrix, m >= 0
//
// Outputs:
//           P - the product, of dimension n * m, an n x m matrix column by column;
//             Error::wrong_value if a dimension is not as stated
//
// See also: linear_map, quad_map, matmul

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polyZonotope/matMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The products of every row of A (a, n k) with every row of B (b, k m), as the matrices column by
/// column: one row (n m) per pair, the row of A the slower index.
Tensor aux_products(const Tensor &A, const Tensor &B, int64_t n, int64_t k, int64_t m) {
    const int64_t a = A.shape()[0], b = B.shape()[0];
    // a matrix column by column is its transpose row by row: C' = B' A'
    const Tensor At = A.reshape({a, 1, k, n}), Bt = B.reshape({1, b, m, k});
    return priv_matmul_nested(Bt, At).reshape({a * b, n * m});
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::matrix_map are wrong.
void aux_check_inputs(const PolyZonotope &self, int64_t n, int64_t k, int64_t m,
                      const PolyZonotope &S) {
    if (!(n >= 0 && k >= 0 && m >= 0 && self.dim() == n * k)) {
        CORA_FAIL(Error::wrong_value,
                  "the dimension of the first set must be n * k = " + std::to_string(n * k) +
                      ", it is " + std::to_string(self.dim()));
    }
    if (!(S.dim() == k * m)) {
        CORA_FAIL(Error::wrong_value,
                  "the dimension of the second set must be k * m = " + std::to_string(k * m) +
                      ", it is " + std::to_string(S.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::matrix_map(const PolyZonotope &S, int64_t n, int64_t k,
                                      int64_t m) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, n, k, m, S);
    }

    // 1. every pair of generators, by the products of the matrices column by column
    return priv_pair_product(*this, S, n * m, [&](const Tensor &A, const Tensor &B) {
        return aux_products(A, B, n, k, m);
    });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
