// within_tol - within_tol elementwise on tensors, as CORA's withinTol
//
// The same infinity agrees with itself; NaN never agrees.
//
// Syntax:
//           Tensor same = within_tol(a, b);
//           Tensor same = within_tol(a, b, tol);
//           Tensor same = within_tol(a_tensor, b);
//           Tensor same = within_tol(a_tensor, b, tol);
//
// Inputs:
//           a, b - tensors of one dtype (broadcast)
//           tol - nonnegative, default: tolerance.h
//           a_tensor - a tensor
//
// Outputs:
//           same - 1 where |a - b| <= tol, or |a - b| / min(|a|, |b|) <= tol, else 0
//
// See also: cora/global/within_tol.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the tensor form of withinTol, which MATLAB gets by vectorization

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/within_tol.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor within_tol(const Tensor &a, const Tensor &b, Tol tol) {
    const Tensor difference = (a - b).abs();
    const Tensor bound = difference.full_like(difference.shape(), resolve_tol(tol, a.dtype()));
    const Tensor relative = difference.divide(a.abs().minimum(b.abs()));
    // equal values include the equal infinities, where the difference is NaN
    return difference.less_equal(bound).maximum(relative.less_equal(bound)).maximum(a.equal(b));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
