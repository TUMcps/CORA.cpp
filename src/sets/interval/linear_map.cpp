// linear_map - the image of an interval under a matrix, enclosed by its interval hull
//
// Row i of the result has the bounds that sum, over k, the smaller (larger) of M(i, k) inf_k and
// M(i, k) sup_k. The result is the smallest interval that contains M x for all x in the interval.
// For an interval matrix the product M * A.
//
// Syntax:
//           R = I.linear_map(M);
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n), or an interval matrix with n
//             rows
//           M - the matrix (..., m, n), with n columns (Error::dimension_mismatch otherwise)
//
// Outputs:
//           R - the interval of dimension m with bounds (batch..., m); for an interval matrix the
//             interval matrix of the product
//
// See also: Zonotope::linear_map, matmul
//
// References: none (CORA cites only a thesis, for the product with a zonotope)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/cont_set/private/priv_shaped_product.h"
#include "sets/interval/private/priv_times.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::linear_map are wrong.
void aux_check_inputs(const Interval &self, const Tensor &M) {
    if (self.tensor_elements()) {
        return priv_check_shaped_product(self, M, false);
    }
    if (!(M.shape().size() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the matrix needs " + std::to_string(self.dim()) +
                                                 " columns (the dimension of I), got the shape " +
                                                 shape_text(M.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::linear_map(const Tensor &M) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M);
    }

    // 1. tensors: M X for every element X, as NumPy's matmul
    if (tensor_elements()) {
        const auto [l, u] = Tensor::matmul_interval(M, shaped(inf_), shaped(sup_));
        const auto [low, high] = priv_real_ends(l, u);
        const auto [flat, shape] = priv_flat_like(*this, low);
        return with_tensor_shape(Interval(flat, priv_flat_like(*this, high).first), shape);
    }
    // 2. an interval is the column (n, 1) of the product
    auto [lo, hi] = Tensor::matmul_interval(M, inf_matrix(), sup_matrix());
    // 3. the image
    const auto [low, high] = priv_real_ends(lo, hi);
    return from_matrix_bounds(low, high);
}

Set Interval::linear_map_impl(const Tensor &M) const { return linear_map(M); }

Set Interval::vectors_impl() const { return with_tensor_shape(*this, {}); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
