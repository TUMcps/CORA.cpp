// atan - the arctangent of a box, as CORA's interval.atan
//
// Syntax:
//           Interval R = I.atan();
//
// Inputs:
//           -
//
// Outputs:
//           R - [atan(inf), atan(sup)]
//
// See also: atan2, Tensor::atan

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/atan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Interval::atan() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return with(inf_.atan(), sup_.atan());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
