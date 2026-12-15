// interval - the interval hull of a zonotope
//
// Syntax:
//           Interval I = Z.interval();
//
// Inputs:
//           Z - a zonotope with center c (batch..., n) and generators G (batch..., h, n)
//
// Outputs:
//           I - the smallest interval that contains Z, with center c and radius sum_j |G_j|
//
// Guarantee: outer
//
// See also: box, Interval

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/interval.m
// CORA: matrixSet/@matZonotope/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/interval/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Interval Zonotope::interval_impl() const {
    // 1. the interval enclosure of a vector zonotope: its radius is one fused sum (a column vector)
    if (elem_rank_ == 1) {
        const Tensor r = G_.abs_sum_rows().squeeze(-1);
        return {c_ - r, c_ + r};
    }
    // 2. the radius of a matrix zonotope: the sum of |G| over h
    const Tensor r = G_.abs().sum(-3);
    // 3. interval
    return Interval::matrix(c_ - r, c_ + r);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
