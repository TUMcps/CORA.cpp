// matrix_map - the product of two matrix-valued polynomial zonotopes
//
// Both sets hold a matrix in their coordinates, column by column: pZ an n x k matrix, S a k x m
// matrix. With [c, G] the center and the dependent generators, the product has one generator per
// pair of them (those of pZ the slower index): the matrix product of the two, with the sum of the
// exponents. This is exact over the shared factors, and the sum over k runs from the last term to
// the first. The center is 0, since the pair of the centers is a generator of exponent 0. The
// independent generators are the pairs of GI of pZ with [c, G] of S, of both independent blocks,
// and of [c, G] of pZ with GI of S, in that order; a product of two independent factors is a new
// independent factor, so the result encloses. The order of the blocks differs from CORA's, which
// moves the constant to the center (docs/cora-differences.md).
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
// See also: linear_map, quad_map

// Authors:       Claude Sonnet 5.5
// Written:       23-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polyZonotope/matMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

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

/// The exponents of the pairs of generators: both exponent matrices (with the center's zero column)
/// over the union of the identifiers, the columns of the first the slower index.
Exponents aux_pair_exponents(const Exponents &Ea, const Exponents &Eb, const MergedIds &ids) {
    const Exponents E1 = priv_extended_exponents(
        priv_extend_exponents(Ea, ids.position1, ids.id.size()), ids.id.size());
    const Exponents E2 = priv_extended_exponents(
        priv_extend_exponents(Eb, ids.position2, ids.id.size()), ids.id.size());
    Exponents E;
    E.reserve(E1.size() * E2.size());
    for (const std::vector<int> &x : E1) {
        for (const std::vector<int> &y : E2) {
            std::vector<int> e = x;
            for (std::size_t r = 0; r < e.size(); ++r) {
                e[r] += y[r];
            }
            E.push_back(std::move(e));
        }
    }
    return E;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::matrix_map are wrong.
void aux_check_inputs(const PolyZonotope &self, int64_t n, int64_t k, int64_t m,
                      const PolyZonotope &S) {
    if (!(n >= 0 && k >= 0 && m >= 0 && self.dim() == n * k)) {
        CORA_FAIL(Error::wrong_value,
                  "matrix_map: the dimension of the first set must be n * k = " +
                      std::to_string(n * k) + ", it is " + std::to_string(self.dim()));
    }
    if (!(S.dim() == k * m)) {
        CORA_FAIL(Error::wrong_value,
                  "matrix_map: the dimension of the second set must be k * m = " +
                      std::to_string(k * m) + ", it is " + std::to_string(S.dim()));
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

    // 1. the union of the identifiers
    const MergedIds ids = priv_merge_ids(id_, S.id_);
    // 2. the exponents of the pairs of generators
    Exponents E = aux_pair_exponents(E_, S.E_, ids);
    // 3. the center and generators of the first set as rows
    const Tensor ext1 = Tensor::concat({c_.expand_dims(0), G_}, -2);
    // 4. the same for the second set
    const Tensor ext2 = Tensor::concat({S.c_.expand_dims(0), S.G_}, -2);
    // 5. the three blocks of independent pairs
    const Tensor GI =
        Tensor::concat({aux_products(GI_, ext2, n, k, m), aux_products(GI_, S.GI_, n, k, m),
                        aux_products(ext1, S.GI_, n, k, m)},
                       -2);
    // 6. the set
    return {c_.zeros_like({n * m}), aux_products(ext1, ext2, n, k, m), GI, std::move(E), ids.id,
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
