// abs - the elementwise absolute value of an interval
//
// Each entry [l, u] becomes the set {|x| : l <= x <= u}, which is the interval [max(0, l, -u),
// max(-l, u)]. Exact; an empty member stays empty.
//
// Syntax:
//           A = I.abs();
//
// Inputs:
//           I - an interval with bounds inf, sup (batch..., elem...): an interval (batch..., n) or
//             an interval matrix (batch..., r, c)
//
// Outputs:
//           A - the interval of |x| over I, with bounds (batch..., elem...)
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
#include "cora/global/settings.h"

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
