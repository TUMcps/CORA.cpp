// priv_square_terms - the sums that the square and the second-order terms share
//
// See also: priv_square_terms.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the sums that square and the second-order terms share.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_square_terms.h"
#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/tensor/tensor.h"

#include <utility>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, Tensor> priv_dependent_sums(const Interval &A) {
    // 1. the products of all (i, k, j), as in a matrix product
    const auto [lo, hi] = priv_times(A.inf().expand_dims(-1), A.sup().expand_dims(-1),
                                     A.inf().expand_dims(-3), A.sup().expand_dims(-3));
    // 2. the identity, whose entries mark the terms k = j
    const Tensor identity = A.inf().eye_like(A.inf().size(-1));
    // 3. the terms to skip: k = i and k = j
    const Tensor skipped = identity.expand_dims(-1).maximum(identity.expand_dims(0));
    // 4. zero in place of a skipped term
    const Tensor zero = lo.zeros_like();
    // 5. the sums over k of the other terms
    return {Tensor::where(skipped, zero, lo).sum(-2), Tensor::where(skipped, zero, hi).sum(-2)};
}

std::pair<Tensor, Tensor> priv_diagonal_pair_sums(const Interval &A) {
    // 1. the diagonals of the lower and the upper bounds
    const Tensor lo = A.inf().diagonal(), hi = A.sup().diagonal();
    // 2. the sums of the pairs of diagonal entries: entry (i, j) is d_i + d_j
    return {lo + lo.matrix_transpose(), hi + hi.matrix_transpose()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
