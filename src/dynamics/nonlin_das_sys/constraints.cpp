// constraints - the constraints g of a differential-algebraic system at points
//
// Evaluates g(x, y, u) at one point or at N points. The rows of the points are the columns of
// constraints_columns, so the result is exact up to a transposition.
//
// Raises Error::dimension_mismatch if a point has another shape.
//
// Syntax:
//           g = sys.constraints(x, y, u);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the states, N points (N, n) or one point (n)
//           y - the algebraic variables, N points (N, p) or one point (p)
//           u - the inputs, N rows (N, m) or one input (m) for all points
//
// Outputs:
//           g - g(x, y, u), (N, p) for N points or (p) for one point
//
// See also: constraints_columns, dynamics

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp
// CORA: contDynamics/@nonlinDASys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/nonlin_das_sys/private/priv_on_columns.h"


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

Tensor NonlinDASys::constraints(const Tensor &x, const Tensor &y, const Tensor &u) const {
    // 1. the constraints on the columns of the points
    return priv_on_columns(x, y, u, [&](const Tensor &xc, const Tensor &yc, const Tensor &uc) {
        return constraints_columns(xc, yc, uc);
    });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
