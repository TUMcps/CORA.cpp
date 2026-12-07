// prod - the product of the rows or the columns of an interval matrix, as CORA's interval.prod
//
// A NaN corner (0 * Inf) is taken as 0. The factors are folded from the last to the first, as
// CORALean's prod, so the roundings agree with it.
//
// Syntax:
//           Interval R = I.prod();
//           Interval R = I.prod(dim);
//
// Inputs:
//           dim - 1: multiply the rows, 2: the columns; default: 1, or 2 for a single row
//
// Outputs:
//           R - the product of the entries of each column (row) with the interval product
//
// See also: times, sum

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/prod.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/private/priv_times.h"
#include "cora/cont_set/interval/interval.h"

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
    // 6. the box
    return along == 1 ? from_matrix(lo, hi)
                      : from_matrix(lo.matrix_transpose(), hi.matrix_transpose());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
