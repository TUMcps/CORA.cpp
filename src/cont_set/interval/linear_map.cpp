// linear_map - the linear map M * I of a box, as CORA's interval.mtimes
//
// Each bound sums the smaller (larger) of m_ik inf_k and m_ik sup_k.
//
// Syntax:
//           Ires = I.linear_map(M);
//
// Inputs:
//           M - matrix (..., n, n)
//
// Outputs:
//           Ires - the interval hull of M * I, as CORA
//
// See also: Zonotope::linear_map
//
// References: none (CORA cites only a thesis, for the product with a zonotope)

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/mtimes.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::linear_map are wrong.
void aux_check_inputs(const Interval &self, const Tensor &M) {
    if (!(M.shape().size() >= 2 && M.shape().back() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "linear_map: the matrix needs " + std::to_string(self.dim()) +
                      " columns (the dimension of I), got the shape " + shape_text(M.shape()));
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

    // 1. a box is the column (n, 1) of the product
    auto [lo, hi] = Tensor::matmul_interval(M, inf_matrix(), sup_matrix());
    // 2. the image
    return from_matrix(std::move(lo), std::move(hi));
}

Set Interval::linear_map_impl(const Tensor &M) const { return linear_map(M); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
