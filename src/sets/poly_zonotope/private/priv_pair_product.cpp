// priv_pair_product - every generator of a polynomial zonotope times every one of another
//
// With the center and the dependent generators [c, G] of both sets, the product has one generator
// per pair of them (those of a the slower index), with the sum of the exponents over the union of
// the identifiers; the center is 0, since the pair of the centers is a generator of exponent 0. The
// independent generators are the pairs of GI of a with [c, G] of b, of both independent blocks, and
// of [c, G] of a with GI of b, in that order: a product of two independent factors is a new
// independent factor, so the result encloses. Nothing is merged. matrix_map and the products of two
// sets (matmul, times) run on it.
//
// Syntax:
//           P = priv_pair_product(a, b, n, products);
//
// Inputs:
//           a - the first set
//           b - the second set
//           n - the dimension of the product
//           products - the products of every row of A (p, na) with every row of B (q, nb), one
//             row (n) per pair, the row of A the slower index
//
// Outputs:
//           P - the product, of dimension n, with center 0
//
// See also: priv.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@polyZonotope/matMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope priv_pair_product(const PolyZonotope &a, const PolyZonotope &b, int64_t n,
                               const PairProducts &products) {
    // 1. the union of the identifiers
    const MergedIds ids = priv_merge_ids(a.ids(), b.ids());
    // 2. the exponents of the pairs of generators
    Exponents E = aux_pair_exponents(a.exponents(), b.exponents(), ids);
    // 3. the center and generators of the first set as rows
    const Tensor ext1 = Tensor::concat({a.center().expand_dims(0), a.generators()}, -2);
    // 4. the same for the second set
    const Tensor ext2 = Tensor::concat({b.center().expand_dims(0), b.generators()}, -2);
    // 5. the three blocks of independent pairs
    const Tensor &GIa = a.independent_generators(), &GIb = b.independent_generators();
    const Tensor GI =
        Tensor::concat({products(GIa, ext2), products(GIa, GIb), products(ext1, GIb)}, -2);
    // 6. the set
    return {a.center().zeros_like({n}), products(ext1, ext2), GI, std::move(E), ids.id,
            detail::Verbatim{}};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
