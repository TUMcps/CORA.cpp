// sign - the sign of a box, as CORA's interval.sign
//
// It is tighter than CORALean's float definition, which reads a strictly positive lower bound as
// 0 because a float comparison certifies only <=.
//
// Syntax:
//           Interval R = I.sign();
//
// Inputs:
//           -
//
// Outputs:
//           R - [sign(inf), sign(sup)] elementwise, the hull of the image (sign is monotone)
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
