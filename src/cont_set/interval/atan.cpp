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

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/atan.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::atan() const {
    // check inputs
    InputChecks checks;

    // 1. increasing
    return with(inf_.atan(), sup_.atan());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
