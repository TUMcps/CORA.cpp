// sum - the sum of the entries of an interval matrix along a dimension
//
// Dimension 1 adds the entries down each column, which gives a row; dimension 2 adds along each
// row, which gives a column. The bounds add.
//
// Syntax:
//           R = I.sum();
//           R = I.sum(dim);
//
// Inputs:
//           I - an interval matrix with bounds (batch..., r, c), or an interval (batch..., n) as a
//             column
//           dim - the dimension to add along: 1 or 2 (Error::wrong_value otherwise); optional,
//             default: 1, or 2 for a single row
//
// Outputs:
//           R - the interval matrix of the sums (batch..., 1, c) or (batch..., r, 1); an interval
//             if the operand is an interval and the result a column
//
// See also: prod, plus

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/sum.m
// CORALean: ContSet/Interval/Float/Operations/Sum1.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"

#include <optional>
#include <string>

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
    return from_matrix_bounds(inf_matrix().sum(axis, true), sup_matrix().sum(axis, true));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
