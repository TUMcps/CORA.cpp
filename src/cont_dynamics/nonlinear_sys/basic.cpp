// basic - the small functions of NonlinearSys: queries on the dynamics
//
// Syntax:
//           b = sys.is_affine();
//
// Inputs:
//           sys - a nonlinear system
//
// Outputs:
//           b - whether all second derivatives of f vanish identically, so that f is affine in (x,
//             u)
//
// See also: nonlinear_sys

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"

#include <algorithm>

using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// ========================================  is_affine  ======================================= //
// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

/// Whether all second derivatives of f vanish identically.
bool NonlinearSys::is_affine() const {
    return std::all_of(hessian_.begin(), hessian_.end(), [](const Expr &h) { return h.is_zero(); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
