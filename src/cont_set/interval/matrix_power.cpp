// matrix_power - the power of a square interval matrix
//
// The identity for k = 0, else the product A (A (... A)) of k factors; each product is the
// enclosure of matmul. So a 1 x 1 interval is treated as a matrix: [-1, 2]^2 = [-2, 4], which is
// sound but looser than the exact square [0, 4] that the elementwise power gives.
//
// Syntax:
//           P = A.matrix_power(k);
//
// Inputs:
//           A - a square interval matrix with bounds (batch..., n, n); another shape is
//             Error::dimension_mismatch
//           k - the exponent, a nonnegative integer (Error::wrong_value otherwise)
//
// Outputs:
//           P - the interval matrix with bounds (batch..., n, n); the point matrix I for k = 0
//
// See also: kron, linear_map, power

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Dmitry Grebenyuk
// CORA: contSet/@interval/mpower.m
// CORA: matrixSet/@intervalMatrix/mpower.m
// CORALean: ContSet/Interval/Float/Operations/MatPow.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_matmul.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::matrix_power are wrong.
void aux_check_inputs(const Interval &self, const Tensor &inf, int64_t exponent) {
    if (!(self.dim(1) == self.dim(2))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "matrix_power: the base must be a square matrix, got the shape " +
                      shape_text(inf.shape()));
    }
    if (!(exponent >= 0)) {
        CORA_FAIL(Error::wrong_value, "matrix_power: the exponent must be nonnegative, got " +
                                          std::to_string(exponent));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::matrix_power(int64_t exponent) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, inf_, exponent);
    }

    // 1. the zeroth power
    if (exponent == 0) {
        const Tensor identity = inf_.eye_like(dim(2)) + inf_matrix().zeros_like();
        return from_matrix_bounds(identity, identity);
    }
    // 2. the base
    Interval P = *this;
    // 3. repeated products
    for (int64_t i = 1; i < exponent; ++i) {
        P = priv_matmul(*this, P);
    }
    // 4. the power
    return P;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
