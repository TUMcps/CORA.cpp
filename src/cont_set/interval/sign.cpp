// sign - the sign of an interval, elementwise
//
// sign is monotone, so the image is [sign(inf), sign(sup)]. An entry that straddles 0 gives [-1,
// 1].
//
// Syntax:
//           R = I.sign();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           R - the interval of sign(x) with bounds (batch..., elem...)
//
// See also: abs, round

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Sebastian Mair, Mark Wetzlinger
// CORA: contSet/@interval/sign.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::sign() const {
    // check inputs
    InputChecks checks;

    // 1. the signs of the ends
    return with(inf_.sign(), sup_.sign());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
