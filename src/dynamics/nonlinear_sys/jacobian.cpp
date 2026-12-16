// jacobian - the Jacobians of f at a point
//
// Raises Error::dimension_mismatch if x or u is no vector of the system's dimension.
//
// Syntax:
//           J = sys.jacobian(x);
//           J = sys.jacobian(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the point of the states (n)
//           u - the point of the inputs (m); optional, none for a system without inputs
//
// Outputs:
//           J - the Jacobians: J.x = df/dx (r, n), J.u = df/du (r, m), J.y undefined
//
// See also: jacobian_columns, hessian

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <optional>


namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// The point and the input are vectors; the Jacobians of the columns are those of the point.
Jacobians NonlinearSys::jacobian(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_vectors(x, u);
    }

    // 1. the point is one column of the evaluation
    return jacobian_columns(x.expand_dims(-1),
                            u ? std::optional<Tensor>(u->expand_dims(-1)) : std::nullopt);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
