// dynamics - the dynamics f of a nonlinear system at points
//
// Evaluates f(x, u) at one point or at N points. The rows of the points are the columns of
// dynamics_columns, so the result is exact up to a transposition.
//
// The entry point is ContDynamics::dynamics, which raises Error::dimension_mismatch if x or u has
// another shape.
//
// Syntax:
//           f = sys.dynamics(x);
//           f = sys.dynamics(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the states, N points (N, n) or one point (n)
//           u - the inputs, N rows (N, m) or one input (m) for all points; optional, none for a
//             system without inputs
//
// Outputs:
//           f - f(x, u), (N, r) for N points or (r) for one point
//
// See also: dynamics_columns, jacobian, hessian

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation
// CORA: contDynamics/@nonlinearSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// The rows of the points run through the columns of CORA: a transpose is exact.
Tensor NonlinearSys::dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. whether x is one point
    const bool vector = x.shape().size() == 1;
    // 2. the columns of a point or a batch
    const auto columns = [](const Tensor &t) {
        return t.shape().size() == 1 ? t.expand_dims(-1) : t.matrix_transpose();
    };
    // 3. the dynamics on the columns
    const Tensor f =
        dynamics_columns(columns(x), u ? std::optional<Tensor>(columns(*u)) : std::nullopt);
    // 4. the values in the shape of x
    return vector ? f.squeeze(-1) : f.matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
