// atan - the arctangent of an interval, elementwise
//
// atan increases and is defined on the whole line: [atan(inf), atan(sup)].
//
// Syntax:
//           R = I.atan();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval [atan(inf), atan(sup)] with bounds (batch..., elem...)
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
#include "cora/global/settings.h"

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
