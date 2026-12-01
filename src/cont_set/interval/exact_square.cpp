// exact_square - the entrywise range of M * M over an interval matrix, as CORA's exactSquare
//
// Each entry of M occurs once in it but the diagonal, which is squared as a number, so the
// diagonal term is exact; the lower end of a diagonal square is 0 unless the interval is on one
// side of 0.
//
// Syntax:
//           Interval S = A.exact_square();
//
// Inputs:
//           -   (A is square)
//
// Outputs:
//           S - entry (i, j) is the hull of the values of (M * M)(i, j) over the matrices M of A
//
// See also: dependent_terms, matmul
//
// References:
//    [1] O. Kosheleva, V. Kreinovich, G. Mayer, H. T. Nguyen. "Computing the cube of an interval
//        matrix is NP-hard", Proc. ACM Symposium on Applied Computing, 2005, pp. 1449-1453.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/exactSquare.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_square_terms.h"
#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::exact_square are wrong.
void aux_check_inputs(const Interval &self, const Tensor &inf) {
    if (!(self.dim(1) == self.dim(2)))
        CORA_FAIL(Error::dimension_mismatch,
                  "exact_square: the matrix must be square, got the shape " +
                      shape_text(inf.shape()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::exact_square() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(*this, inf_);

    // a box of one coordinate is the 1 x 1 matrix
    if (elem_rank_ == 1) {
        const Interval square = matrix(inf_matrix(), sup_matrix()).exact_square();
        return from_matrix(square.inf_, square.sup_);
    }
    const Tensor &lo = inf_, &hi = sup_;
    const auto [pair_lo, pair_hi] = priv_diagonal_pair_sums(*this);
    const auto [sum_lo, sum_hi] = priv_dependent_sums(*this);
    // off the diagonal: A(i, j) (A(i, i) + A(j, j)) plus the terms that occur once
    const auto [off_lo, off_hi] = priv_times(lo, hi, pair_lo, pair_hi);
    // on it: the square of the diagonal entry, 0 at the lower end if the entry straddles 0
    const Tensor a = lo.diagonal(), b = hi.diagonal(), zero = a.zeros_like();
    const Tensor aa = a.multiply(a), bb = b.multiply(b);
    const Tensor one_sided = a.greater_equal(zero).maximum(b.less_equal(zero));
    const Tensor diagonal_lo = Tensor::where(one_sided, aa.minimum(bb), zero);
    const Tensor identity = lo.eye_like(lo.size(-1));
    const Tensor head_lo = Tensor::where(identity, diagonal_lo, off_lo);
    const Tensor head_hi = Tensor::where(identity, aa.maximum(bb), off_hi);
    return with(head_lo + sum_lo, head_hi + sum_hi);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
