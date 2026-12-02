// interval - the interval hull of a zonotope, as CORA's interval(Z)
//
// Syntax:
//           Interval I = Z.interval();
//
// Inputs:
//           -
//
// Outputs:
//           I - the smallest box containing Z: center c, radius sum_j |G_j|
//
// See also: Interval

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/interval.m
// CORA: matrixSet/@matZonotope/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Interval Zonotope::interval_impl() const {
    // 1. the box of a vector zonotope: its radius is one fused sum (a column, as a vector)
    if (elem_rank_ == 1) {
        const Tensor r = G_.abs_sum_rows().squeeze(-1);
        return {c_ - r, c_ + r};
    }
    // 2. the radius of a matrix zonotope: the sum of |G| over h
    const Tensor r = G_.abs().sum(-3);
    // 3. box
    return Interval::matrix(c_ - r, c_ + r);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
