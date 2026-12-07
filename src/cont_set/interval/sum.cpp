// sum - the sum of the entries of an interval matrix along a dimension, as CORA's interval.sum
//
// The sums nest to the right, as CORALean's sum, so the roundings agree with it.
//
// Syntax:
//           Interval R = I.sum();
//           Interval R = I.sum(dim);
//
// Inputs:
//           dim - 1: down the rows, 2: along the columns; default: 1, or 2 for a single row
//
// Outputs:
//           R - the bounds summed
//
// See also: prod, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/sum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::sum are wrong.
void aux_check_inputs(const Interval &self, std::optional<int> dim) {
    const int along = dim.value_or(self.dim(1) == 1 ? 2 : 1);
    if (!(along == 1 || along == 2)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("sum: the second argument must be either 1 or 2"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::sum(std::optional<int> dim) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, dim);
    }

    // 1. the dimension
    const int along = dim.value_or(this->dim(1) == 1 ? 2 : 1);

    // 2. the axis
    const int axis = along == 1 ? -2 : -1;
    // 3. the sum
    return from_matrix(inf_matrix().sum(axis, true), sup_matrix().sum(axis, true));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
