// ball_radius - the radius of the smallest ball around the center that holds an interval
//
// The radius is the 2-norm of the half-widths (sup - inf) / 2 over all entries of the interval, or
// of the matrix.
//
// Syntax:
//           r = I.ball_radius();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., n) or (batch..., r, c)
//
// Outputs:
//           r - the radius sqrt(sum_i ((sup_i - inf_i) / 2)^2), (batch...)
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
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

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
