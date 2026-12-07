// sin - the sine of a box, as CORA's interval.sin
//
// Nothing rounds outward, as in CORA.
//
// Syntax:
//           Interval R = I.sin();
//
// Inputs:
//           -
//
// Outputs:
//           R - cos(I - pi/2), with the case analysis of cos on the multiples of 2 pi
//
// See also: cos, sinh
//
// References:
//    [1] M. Althoff, D. Grebenyuk. "Implementation of interval arithmetic in CORA 2016", ARCH16.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Dmitry Grebenyuk, Mark Wetzlinger
// CORA: contSet/@interval/sin.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

#include <numbers>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::sin() const {
    // check inputs
    InputChecks checks;

    // 1. half of pi
    constexpr double kHalfPi = std::numbers::pi / 2;
    // 2. a shifted cosine
    return with(inf_ - kHalfPi, sup_ - kHalfPi).cos();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
