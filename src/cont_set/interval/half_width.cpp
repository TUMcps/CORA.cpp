// half_width - the half-width of each entry of an interval
//
// Half of the difference of the bounds, (sup - inf) / 2: the radius around the center.
//
// Syntax:
//           r = I.half_width();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...)
//
// Outputs:
//           r - the half-widths (batch..., elem...), of the shape of the bounds
//
// See also: center, ball_radius

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/rad.m
// CORA: matrixSet/@intervalMatrix/rad.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::half_width() const {
    // check inputs
    InputChecks checks;

    // 1. half the width
    return (sup_ - inf_) * 0.5;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
