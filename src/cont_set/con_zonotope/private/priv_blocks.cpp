// priv_blocks - the exact set maps that the operations of the class share
//
// Syntax:
//           ConZonotope c = priv_compact(cz);
//           ConZonotope s = priv_minkowski_sum(cz1, cz2);
//
// Inputs:
//           czs - constrained zonotopes, or their tensors, of one batch shape
//
// Outputs:
//           R - the compacted set, the sum or the intersection
//
// See also: con_zonotope.h, global/blocks.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB writes blkdiag and horizontal concatenation inline

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/blocks.h"
#include "global/format.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The positions in [0, count) where `keep` (a tensor with `count` entries) is nonzero.
std::vector<int64_t> aux_positions(const Tensor &keep, int64_t count) {
    // 1. the flags without autograd history
    Tensor flat = keep.detach();
    // 2. of a batch, what some member keeps
    while (flat.ndim() > 1) {
        flat = flat.any(0);
    }
    // 3. the positions of the nonzero flags
    return flat.reshape({count}).nonzero();
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Pairs and corners -------------------------------------------------------------------------------

void priv_check_pair(const char *operation, const ConZonotope &a, const ConZonotope &b,
                     bool same_dim) {
    // 1. the message prefix
    const std::string name = std::string(operation) + ": ";
    // 2. the shapes of the centers; their leading axes are the batch
    const Shape shape_a = a.c().shape(), shape_b = b.c().shape();
    // 3. the sets have one batch shape
    if (!std::equal(shape_a.begin(), shape_a.end() - 1, shape_b.begin(), shape_b.end() - 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  name + "the sets must have the same batch shape, got " + shape_text(shape_a) +
                      " and " + shape_text(shape_b));
    }
    // 4. the sets have one dimension, where required
    if (same_dim && a.dim() != b.dim()) {
        CORA_FAIL(Error::dimension_mismatch, name + "the sets differ in dimension, " +
                                                 std::to_string(a.dim()) + " and " +
                                                 std::to_string(b.dim()));
    }
}


// Compacting --------------------------------------------------------------------------------------

std::vector<int64_t> priv_nonzero_rows(const Tensor &A, const Tensor &b) {
    // 1. the rows [A b]
    const Tensor rows = Tensor::concat({A, b}, -1);
    // 2. a row is kept if [A b] has a nonzero entry
    return aux_positions(rows.not_equal(rows.zeros_like()).any(-1), A.shape()[A.ndim() - 2]);
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> priv_nonzero_parts(const ConZonotope &cz) {
    // 1. the columns [G; A]
    const Tensor cols = Tensor::concat({cz.generators().matrix_transpose(), cz.A()}, -2);
    // 2. a column is kept if [G; A] has a nonzero entry
    const Tensor col_used = cols.not_equal(cols.zeros_like()).any(-2);
    // 3. the kept rows of [A b] and the kept columns
    return {priv_nonzero_rows(cz.A(), priv_b_column(cz)),
            aux_positions(col_used, cz.A().shape().back())};
}

ConZonotope priv_compact(const ConZonotope &cz) {
    // 1. the rows and columns that are not all zero
    const auto [rows, cols] = priv_nonzero_parts(cz);
    // 2. the set without the others: rows 0 = 0 go, an infeasible zero row 0 = b stays
    return {cz.c(), (select_columns(cz.generators().matrix_transpose(), cols)).matrix_transpose(),
            cz.factor_polytope().select_cols(cols).select_rows({}, rows)};
}


// Set maps ----------------------------------------------------------------------------------------

ConZonotope priv_affine_image(const ConZonotope &cz, const Tensor &M,
                              const std::optional<Tensor> &t) {
    // 1. the image of the center and the generators
    auto [c, G] = Tensor::zonotope_linear_map(M, cz.c(), cz.generators());
    // 2. the shift by the point t (..., n)
    if (t) {
        c = c + *t;
    }
    // 3. the constraints are unchanged
    return {c, G, cz.factor_polytope()};
}

Polytope priv_factor_product(const ConZonotope &cz1, const ConZonotope &cz2) {
    // 1. the factors of cz1 with zeros for those of cz2, above zeros with the factors of cz2
    const int64_t m1 = cz1.nr_generators(), m2 = cz2.nr_generators();
    return cz1.factor_polytope()
        .lift(m1 + m2)
        .stack_rows(cz2.factor_polytope().lift(m1 + m2, priv_positions(m1, m2)));
}

ConZonotope priv_minkowski_sum(const ConZonotope &cz1, const ConZonotope &cz2) {
    // 1. the centers add, the generators join, the constraints stand on the block diagonal
    return {cz1.c() + cz2.c(), Tensor::concat({cz1.generators(), cz2.generators()}, -2),
            priv_factor_product(cz1, cz2)};
}

ConZonotope priv_agreement(const ConZonotope &cz1, const ConZonotope &cz2, const Tensor &Mc,
                           const Tensor &MG) {
    // 1. the dimension n and the number m2 of factors of the second set
    const int64_t n = cz1.dim(), m2 = cz2.nr_generators();
    // 2. the factors of both sets, the first set's generators carry the result
    const Tensor G = Tensor::concat({cz1.generators(), zeros_block(cz1.generators(), m2, n)}, -2);
    // 3. the negated generators of the second set (0 - G keeps zeros +0, as the oracle reads them)
    const Tensor negated = cz2.generators().zeros_like() - cz2.generators();
    // 4. one equality per dimension makes the two images agree
    const Tensor agree = Tensor::concat({MG, negated}, -2).matrix_transpose();
    // 5. the factors of both sets with the equalities
    return {cz1.c(), G,
            priv_factor_product(cz1, cz2).stack_rows(Polytope::equalities(agree, cz2.c() - Mc))};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
