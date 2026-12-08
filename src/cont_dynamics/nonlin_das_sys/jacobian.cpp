// jacobian - the jacobian of NonlinDASys
//
// Syntax:
//           res = N.jacobian(x, y, u);
//
// Inputs:
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//
// Outputs:
//           res - the Jacobians of f and of g (a pair)
//
// See also: nonlin_das_sys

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
