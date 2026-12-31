// matmul - the product of an interval matrix with an interval matrix or a matrix of numbers
//
// Entry (i, j) of A B is the sum over k of the hull of the products of the bounds of A(i, k) and
// B(k, j), taken at the corners. An interval is the column (n, 1). A matrix M times an interval is
// linear_map, a number times an interval is the operator s * I.
//
// Syntax:
//           C = A.matmul(B);
//           C = A.matmul(M);
//           C = A * B;
//           C = A * M;
//
// Inputs:
//           A - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n)
//           B - an interval matrix (batch..., c, p) whose rows are the columns of A
//             (Error::dimension_mismatch otherwise)
//           M - a matrix of numbers (..., c, p), whose rows are the columns of A
//             (Error::dimension_mismatch otherwise)
//
// Outputs:
//           C - the interval matrix (batch..., r, p); an interval if A is an interval and p is 1
//
// See also: linear_map, matrix_power, Zonotope::linear_map
//
// References: none (CORA cites only a thesis, for the product with a zonotope)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_shaped_product.h"
#include "sets/interval/private/priv_matmul.h"
#include "sets/interval/private/priv_times.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::matmul are wrong.
void aux_check_inputs(const Interval &self, const Tensor &M) {
    if (self.tensor_elements()) {
        return priv_check_shaped_product(self, M, true);
    }
    if (!(M.ndim() >= 2 && M.size(-2) == self.dim(2))) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim(2)) +
                                                 " rows, got the shape " + shape_text(M.shape()));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::matmul are wrong.
void aux_check_inputs(const Interval &self, const Interval &B, const Tensor &inf) {
    if (!(self.dim(2) == B.dim(1))) {
        CORA_FAIL(Error::dimension_mismatch, "the inner dimensions differ, " +
                                                 shape_text(inf.shape()) + " times " +
                                                 shape_text(B.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::matmul(const Interval &B) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, B, inf_);
    }

    // 1. the product
    return priv_matmul(*this, B);
}

// a matrix of numbers on the right; on the left it is linear_map
Interval Interval::matmul(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. tensors: X M for every element X, as NumPy's matmul
    if (tensor_elements()) {
        const auto [l, u] = Tensor::interval_matmul(shaped(inf_), shaped(sup_), M);
        const auto [low, high] = priv_real_ends(l, u);
        const auto [flat, shape] = priv_flat_like(*this, low);
        return with_tensor_shape(Interval(flat, priv_flat_like(*this, high).first), shape);
    }
    // 2. the product with the matrix
    auto [lo, hi] = Tensor::interval_matmul(inf_matrix(), sup_matrix(), M);
    // 3. the interval
    const auto [low, high] = priv_real_ends(lo, hi);
    return from_matrix_bounds(low, high);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
