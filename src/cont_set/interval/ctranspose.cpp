// ctranspose - the conjugate transpose of an interval matrix
//
// The bounds are real, so this is the transpose of the bounds.
//
// Syntax:
//           R = I.ctranspose();
//
// Inputs:
//           I - an interval with bounds (batch..., r, c); an interval (batch..., n) is the column
//             (n, 1)
//
// Outputs:
//           R - the interval with the bounds transposed (batch..., c, r)
//
// See also: transpose

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/ctranspose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::ctranspose() const {
    // check inputs
    InputChecks checks;

    // 1. the transpose
    return transpose();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
