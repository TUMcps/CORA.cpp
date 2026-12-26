// priv_at_most - where one number is at most another, up to a tolerance
//
// A distance exactly at the bound passes: the comparison is strict or the two agree within tol.
//
// Syntax:
//           Tensor ok = priv_at_most(a, b, tol);
//
// Inputs:
//           a - the left side (batch..., n)
//           b - the right side (batch..., n), of the dtype of a, broadcast against it
//           tol - nonnegative
//
// Outputs:
//           ok - flags (batch..., n): 1 where a <= b or the two agree up to tol, else 0
//
// See also: priv_all, within_tol

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@capsule/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "sets/capsule/private/priv.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor priv_at_most(const Tensor &a, const Tensor &b, double tol) {
    // 1. a <= b, or a and b agree up to tol
    return a.less_equal(b).maximum(within_distance(a, b, tol));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
