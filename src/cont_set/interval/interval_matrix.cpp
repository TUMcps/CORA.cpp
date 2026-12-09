// interval_matrix - the interval matrix [c - r, c + r] of the center and the radius of an interval
//
// Equal to the interval itself up to rounding in the computation of c and r. An interval gives the
// interval matrix of one column.
//
// Syntax:
//           M = I.interval_matrix();
//
// Inputs:
//           I - an interval (batch..., n) or an interval matrix with bounds (batch..., r, c)
//
// Outputs:
//           M - the interval matrix with bounds c - r and c + r, (batch..., n, 1) for an interval,
//             else (batch..., r, c), with the center c and the half-width r of I
//
// See also: center, half_width, from_center_delta

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@interval/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Interval::interval_matrix() const {
    // check inputs
    InputChecks checks;

    // 1. an interval is the matrix of one column
    const Tensor c = elem_rank_ == 1 ? center().expand_dims(-1) : center(),
                 r = elem_rank_ == 1 ? half_width().expand_dims(-1) : half_width();
    // 2. an infinite bound has no center: it stays as it is
    const Tensor finite = r.isfinite();
    const Tensor lo = elem_rank_ == 1 ? inf_.expand_dims(-1) : inf_;
    const Tensor hi = elem_rank_ == 1 ? sup_.expand_dims(-1) : sup_;
    // 3. the matrix
    return {Tensor::where(finite, c - r, lo), Tensor::where(finite, c + r, hi), 2, empty_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
