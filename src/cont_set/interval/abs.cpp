// abs - the elementwise absolute value of a box, as CORA's interval.abs
//
// Syntax:
//           Interval A = I.abs();
//
// Inputs:
//           -
//
// Outputs:
//           A - the image {|x|}: [max(0, inf, -sup), max(-inf, sup)]; nothing rounds
//
// See also: Zonotope::interval

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contSet/@interval/abs.m
// CORA: matrixSet/@intervalMatrix/abs.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::abs() const {
    // check inputs
    InputChecks checks;

    // 1. the absolute values
    return with(inf_.maximum(-sup_).maximum(0.0), (-inf_).maximum(sup_));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
