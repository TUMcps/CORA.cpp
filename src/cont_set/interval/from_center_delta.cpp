// from_center_delta - the interval matrix of a center and a delta, as CORA's intervalMatrix(C, D)
//
// CORA's constructor intervalMatrix(C, D) takes the center and the delta, not the bounds; an
// Interval of matrix bounds is the interval matrix itself (CORA's intervalMatrix of an interval).
//
// Syntax:
//           Interval A = Interval::from_center_delta(C, D);
//
// Inputs:
//           C, D - center and delta, matrices (..., rows, cols) of one shape
//
// Outputs:
//           A - the interval matrix [C - |D|, C + |D|]
//
// See also: interval_matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: matrixSet/@intervalMatrix/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "global/format.h"

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::from_center_delta are wrong.
void aux_check_inputs(const Tensor &center, const Tensor &delta) {
    if (!(center.defined() && delta.defined() && center.ndim() >= 2 &&
          center.shape() == delta.shape())) {
        CORA_FAIL(
            Error::wrong_input_in_constructor,
            "from_center_delta: the center and the delta must be matrices of one "
            "shape" +
                (center.defined() && delta.defined()
                     ? ", got " + shape_text(center.shape()) + " and " + shape_text(delta.shape())
                     : std::string(", got an undefined tensor")));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::from_center_delta(const Tensor &center, const Tensor &delta) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(center, delta);
    }

    // 1. the delta is a radius up to its sign
    const Tensor R = delta.abs();
    // 2. the matrix
    return matrix(center - R, center + R);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
