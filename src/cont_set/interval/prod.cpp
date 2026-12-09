// prod - the product of the entries of an interval matrix along a dimension
//
// Dimension 1 multiplies the entries down each column, which gives a row of c results; dimension 2
// multiplies along each row, which gives a column of r results. The factors are folded from the
// last to the first, each product the hull of the corner products. A NaN corner (0 times Inf)
// counts as 0.
//
// Syntax:
//           R = I.prod();
//           R = I.prod(dim);
//
// Inputs:
//           I - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n) as a
//             column
//           dim - the dimension to multiply along: 1 or 2 (Error::wrong_value otherwise); optional,
//             default: 1, or 2 for a single row
//
// Outputs:
//           R - the interval matrix of the products (batch..., 1, c) or (batch..., r, 1); an
//             interval if the operand is an interval and the result a column
//
// See also: times, sum

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/prod.m
// CORALean: ContSet/Interval/Float/Operations/Prod1.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::prod are wrong.
void aux_check_inputs(const Interval &self, std::optional<int> dim) {
    const int along = dim.value_or(self.dim(1) == 1 ? 2 : 1);
    if (!(along == 1 || along == 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("prod: the second argument must be either 1 or 2"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::prod(std::optional<int> dim) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dim);
    }

    // 1. the dimension
    const int along = dim.value_or(this->dim(1) == 1 ? 2 : 1);

    // 2. columns are rows of the transpose
    const Tensor a = along == 1 ? inf_matrix() : inf_matrix().matrix_transpose();
    // 3. upper bounds
    const Tensor b = along == 1 ? sup_matrix() : sup_matrix().matrix_transpose();
    // 4. the products
    Tensor lo = a.slice(-2, 0, 1).ones_like(), hi = lo;
    // 5. one factor after the other
    for (int64_t i = a.size(-2) - 1; i >= 0; --i) {
        std::tie(lo, hi) = priv_times(a.slice(-2, i, i + 1), b.slice(-2, i, i + 1), lo, hi);
    }
    // 6. the interval
    return along == 1 ? from_matrix_bounds(lo, hi)
                      : from_matrix_bounds(lo.matrix_transpose(), hi.matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
