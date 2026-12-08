// jacobian - the Jacobians of f and g of a differential-algebraic system at a point
//
// Error::dimension_mismatch is raised if a point has another shape (with input checks on).
//
// Syntax:
//           [Jf, Jg] = sys.jacobian(x, y, u);
//
// Inputs:
//           sys - a differential-algebraic system with n states, m inputs and p algebraic variables
//           x - the point of the states (n)
//           y - the point of the algebraic variables (p)
//           u - the point of the inputs (m)
//
// Outputs:
//           Jf - the Jacobians of f: Jf.x (n, n), Jf.u (n, m), Jf.y (n, p)
//           Jg - the Jacobians of g: Jg.x (p, n), Jg.u (p, m), Jg.y (p, p)
//
// See also: jacobian_columns, hessian_enclosure

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/tensor/tensor.h"

#include <utility>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::pair<Jacobians, Jacobians> NonlinDASys::jacobian(const Tensor &x, const Tensor &y,
                                                      const Tensor &u) const {
    // 1. the Jacobians at the point as columns
    return jacobian_columns(x.expand_dims(-1), y.expand_dims(-1), u.expand_dims(-1));
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
