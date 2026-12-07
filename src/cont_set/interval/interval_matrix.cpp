// interval_matrix - the interval matrix of the center and radius, as CORA's interval.intervalMatrix
//
// Equal to I up to rounding (an Interval of matrix bounds is CORA's intervalMatrix); a box gives
// the interval matrix of one column.
//
// Syntax:
//           Interval M = I.interval_matrix();
//
// Inputs:
//           -
//
// Outputs:
//           M - [c - r, c + r] with the center c and the radius r of I
//
// See also: center, half_width

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::interval_matrix() const {
    // check inputs
    InputChecks checks;

    // 1. a box is the matrix of one column
    const Tensor c = elem_rank_ == 1 ? center().expand_dims(-1) : center(),
                 r = elem_rank_ == 1 ? half_width().expand_dims(-1) : half_width();
    // 2. the matrix
    return {c - r, c + r, 2, empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
