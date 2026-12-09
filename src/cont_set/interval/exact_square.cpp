// exact_square - the entrywise range of M * M over the matrices M of an interval matrix
//
// Entry (i, j) of M * M is the sum over k of M(i, k) M(k, j). The entry of the result is the hull
// of the values this sum takes over all matrices M in the interval matrix. A diagonal entry that
// occurs twice in a product is squared as a number, so its square has the lower end 0 only where it
// straddles 0. The matrix must be square (Error::dimension_mismatch); an interval of one coordinate
// is the 1 x 1 matrix.
//
// Syntax:
//           S = A.exact_square();
//
// Inputs:
//           A - a square interval matrix with bounds (batch..., n, n)
//
// Outputs:
//           S - the interval matrix with bounds (batch..., n, n); entry (i, j) is the hull of the
//             values of (M * M)(i, j) over M in A
//
// See also: matmul, matrix_power
//
// References:
//    [1] O. Kosheleva, V. Kreinovich, G. Mayer, H. T. Nguyen. "Computing the cube of an interval
//        matrix is NP-hard", Proc. ACM Symposium on Applied Computing, 2005, pp. 1449-1453.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/exactSquare.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_square_terms.h"
#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::exact_square are wrong.
void aux_check_inputs(const Interval &self, const Tensor &inf) {
    if (!(self.dim(1) == self.dim(2))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "exact_square: the matrix must be square, got the shape " +
                      shape_text(inf.shape()));
    }
}

/// The entries of the square without the dependent sums: off the diagonal A(i, j) (A(i, i) +
/// A(j, j)) plus the terms that occur once (the pair sums), on it the square of the diagonal entry,
/// 0 at the lower end if the entry straddles 0.
std::pair<Tensor, Tensor> aux_square_heads(const Tensor &lo, const Tensor &hi,
                                           const std::pair<Tensor, Tensor> &pairs) {
    const auto [off_lo, off_hi] = priv_times(lo, hi, pairs.first, pairs.second);
    const Tensor a = lo.diagonal(), b = hi.diagonal(), zero = a.zeros_like();
    const Tensor aa = a.multiply(a), bb = b.multiply(b);
    // a sign-definite entry
    const Tensor one_sided = a.greater_equal(zero).maximum(b.less_equal(zero));
    const Tensor diagonal_lo = Tensor::where(one_sided, aa.minimum(bb), zero);
    const Tensor identity = lo.eye_like(lo.size(-1));
    return {Tensor::where(identity, diagonal_lo, off_lo),
            Tensor::where(identity, aa.maximum(bb), off_hi)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::exact_square() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, inf_);
    }

    // 1. an interval of one coordinate is the 1 x 1 matrix
    if (elem_rank_ == 1) {
        const Interval square = matrix(inf_matrix(), sup_matrix()).exact_square();
        return from_matrix_bounds(square.inf_, square.sup_);
    }
    // 2. pair sums of the diagonal
    const auto pairs = priv_diagonal_pair_sums(*this);
    // 3. dependent sums
    const auto [sum_lo, sum_hi] = priv_dependent_sums(*this);
    // 4. the entries without the dependent sums
    const auto [head_lo, head_hi] = aux_square_heads(inf_, sup_, pairs);
    // 5. the square
    return with(head_lo + sum_lo, head_hi + sum_hi);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
