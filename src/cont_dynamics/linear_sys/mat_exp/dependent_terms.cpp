// dependent_terms - the square and the second-order Taylor terms of an interval matrix, as CORA's
//
// Entry (i, j) of H is A(i, j) (r + r^2 / 2 (A(i, i) + A(j, j))) + r^2 / 2 times the terms that
// occur once, and on the diagonal the exact range of a r + a^2 r^2 / 2 (its minimum -1/2 where
// -1/r is in A(i, i)). Both are rebuilt from center and radius, as CORA does (CORA adds the
// identity to the center before: the same up to rounding).
//
// Syntax:
//           auto [sq, H] = mat_exp::dependent_terms(A, r);
//           auto [sq, H] = mat_exp::dependent_terms(A_zonotope, r);
//
// Inputs:
//           r - the step;  A is square
//           A_zonotope - a zonotope
//
// Outputs:
//           sq - r^2 [A]^2, the exact square scaled by r^2
//           H - I + [A] r + [A]^2 r^2 / 2, the loop's H
//
// See also: exact_square, expm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/dependentTerms.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_square_terms.h"
#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <utility>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The value a r + (a r)^2 / 2 of the quadratic at a.
Tensor aux_quadratic(const Tensor &a, double r) {
    const Tensor m = a * r;
    return m + m.multiply(m) * 0.5;
}

/// The range of the quadratic over the diagonal entries [a, b] (..., n, 1): the least value of
/// the end points, -1/2 where the vertex -1/r may lie inside, and the greatest value.
std::pair<Tensor, Tensor> aux_quadratic_range(const Tensor &a, const Tensor &b, double r) {
    const double r_squared = r * r;
    const Tensor zero = a.zeros_like();
    const Tensor left_of_box = a * r_squared + r, right_of_box = b * r_squared + r;
    const Tensor off_vertex = left_of_box.greater(zero).maximum(right_of_box.less(zero));
    const Tensor qa = aux_quadratic(a, r), qb = aux_quadratic(b, r);
    return {Tensor::where(off_vertex, qa.minimum(qb), a.full_like(a.shape(), -0.5)),
            qa.maximum(qb)};
}


/// The second-order term W of the series: A(i, j) f(i, j) off the diagonal, the range of the
/// quadratic on it, and r^2 / 2 times the terms that occur once.
std::pair<Tensor, Tensor> aux_second_order(const Interval &A, double r) {
    const Tensor &lo = A.inf(), &hi = A.sup();
    const Tensor scalar_r = lo.full_like({1, 1}, r);
    const Tensor half_r_squared = lo.full_like({1, 1}, 0.5 * (r * r));
    const auto [pair_lo, pair_hi] = priv_diagonal_pair_sums(A);
    const auto [f_lo, f_hi] = priv_times(half_r_squared, half_r_squared, pair_lo, pair_hi);
    const auto [off_lo, off_hi] = priv_times(lo, hi, scalar_r + f_lo, scalar_r + f_hi);
    const auto [range_lo, range_hi] = aux_quadratic_range(lo.diagonal(), hi.diagonal(), r);
    const Tensor identity = lo.eye_like(lo.size(-1));
    const auto [sum_lo, sum_hi] = priv_dependent_sums(A);
    const auto [once_lo, once_hi] = priv_times(half_r_squared, half_r_squared, sum_lo, sum_hi);
    return {Tensor::where(identity, range_lo, off_lo) + once_lo,
            Tensor::where(identity, range_hi, off_hi) + once_hi};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of dependent_terms are wrong.
void aux_check_inputs(const Interval &A) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dependent_terms: the matrix must be square, got the shape " +
                      shape_text(A.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Interval, Interval> mat_exp::dependent_terms(const Interval &A, double r) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A);
    }

    // 1. the exact square of the matrix
    const Interval square = A.exact_square();
    // 2. the factor r^2
    const Tensor r_squared = A.inf().full_like({1, 1}, r * r);
    // 3. r^2 times the square
    const auto [sq_lo, sq_hi] = priv_times(r_squared, r_squared, square.inf(), square.sup());
    // 4. the second-order term
    const auto [w_lo, w_hi] = aux_second_order(A, r);
    // 5. the identity
    const Tensor identity = A.inf().eye_like(A.inf().size(-1));
    // 6. the square and the sum of the series up to the second order
    return {Interval::matrix(sq_lo, sq_hi).interval_matrix(),
            Interval::matrix(identity + w_lo, identity + w_hi).interval_matrix()};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
