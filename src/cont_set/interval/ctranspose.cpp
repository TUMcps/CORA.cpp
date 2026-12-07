// ctranspose - the transpose of an interval matrix, as CORA's interval.ctranspose
//
// The bounds are real, so the conjugate is the identity; nothing rounds.
//
// Syntax:
//           Interval R = I.ctranspose();
//
// Inputs:
//           -
//
// Outputs:
//           R - the bounds transposed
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
