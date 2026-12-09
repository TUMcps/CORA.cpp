// kron - the Kronecker product of intervals and matrices
//
// Block (i, j) of the product is the entry (i, j) of the first factor times the second factor. The
// bounds are the hull of the products of the bounds at the two or four corners. A numeric matrix
// has one corner. The product of two intervals, read as columns, is an interval; any other is an
// interval matrix.
//
// Syntax:
//           P = I.kron(I2);
//           P = I.kron(B);
//           P = Interval::kron(A, I);
//
// Inputs:
//           I - an interval or an interval matrix with bounds (batch..., elem...)
//           I2 - an interval, an interval or an interval matrix
//           B - a numeric matrix (..., p, q); fewer than two dimensions are
//             Error::dimension_mismatch
//           A - a numeric matrix (..., p, q); fewer than two dimensions are
//             Error::dimension_mismatch
//
// Outputs:
//           P - the entrywise hull of the Kronecker products, with bounds (batch..., rows, cols)
//
// See also: matrix_power

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@interval/kron.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::kron are wrong.
void aux_check_inputs(const Tensor &B) {
    if (!(B.ndim() >= 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("kron: the numeric factor must be a matrix"));
    }
}

/// Raises if the inputs of Interval::kron are wrong.
void aux_check_kron_matrix(const Tensor &A) {
    if (!(A.ndim() >= 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("kron: the numeric factor must be a matrix"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::kron(const Interval &I2) const {
    // check inputs
    InputChecks checks;

    // 1. the bound matrices
    const Tensor a = inf_matrix(), b = sup_matrix(), a2 = I2.inf_matrix(), b2 = I2.sup_matrix();
    // 2. the four corner products
    const Tensor c1 = a.kron(a2), c2 = a.kron(b2), c3 = b.kron(a2), c4 = b.kron(b2);
    // 3. their hull
    const Interval K = Interval::matrix(c1.minimum(c2).minimum(c3.minimum(c4)),
                                        c1.maximum(c2).maximum(c3.maximum(c4)));
    // 4. two intervals (columns) give an interval
    return elem_rank_ == 1 && I2.elem_rank_ == 1 ? from_matrix_bounds(K.inf_, K.sup_) : K;
}

Interval Interval::kron(const Tensor &B) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(B);
    }

    // 1. the products at both ends
    const Tensor c1 = inf_matrix().kron(B), c2 = sup_matrix().kron(B);
    // 2. the hull
    return Interval::matrix(c1.minimum(c2), c1.maximum(c2));
}

Interval Interval::kron(const Tensor &A, const Interval &I) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_kron_matrix(A);
    }

    // 1. the products at both ends
    const Tensor c1 = A.kron(I.inf_matrix()), c2 = A.kron(I.sup_matrix());
    // 2. the hull
    return Interval::matrix(c1.minimum(c2), c1.maximum(c2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
