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

// Authors:       Tobias Ladner
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@interval/ctranspose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::ctranspose() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
