// ball_radius - the Euclidean radius of a box, as CORA's interval.radius
//
// The radius of the smallest ball about the center that holds the box.
//
// Syntax:
//           Tensor r = I.ball_radius();
//
// Inputs:
//           -
//
// Outputs:
//           r - the 2-norm of half_width(I) over all entries, (batch...)
//
// See also: half_width, norm

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/radius.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::ball_radius() const {
    // check inputs
    InputChecks checks;

    // 1. squares of the half-widths
    const Tensor squares = half_width().square().sum(-1);
    // 2. the root of their sum
    return (elem_rank_ == 2 ? squares.sum(-1) : squares).sqrt();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
