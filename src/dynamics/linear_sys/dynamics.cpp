// dynamics - the vector field A x + B u + c of a linear system at points
//
// Evaluates f(x, u) = A x + B u + c at one point or at N points, the disturbance being zero. The
// rows of the points are the columns of the matrix products, so the result is exact up to a
// transposition. The entry point is ContDynamics::dynamics, which checks the shapes.
//
// Syntax:
//           Tensor f = sys.dynamics(x);
//           Tensor f = sys.dynamics(x, u);
//
// Inputs:
//           sys - a linear system with n states and m inputs
//           x - the states, N points (N, n) or one point (n)
//           u - the inputs, N rows (N, m) or one input (m) for all points; optional, none for a
//             system without inputs
//
// Outputs:
//           f - A x + B u + c, (N, n) for N points or (n) for one point
//
// See also: flow, ContDynamics::dynamics

// Authors:       Claude Sonnet 5.5
// Written:       11-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/getfcn.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points as columns: one point (n) is one column, N points (N, n) are N columns.
Tensor aux_columns(const Tensor &t) {
    return t.shape().size() == 1 ? t.expand_dims(-1) : t.matrix_transpose();
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor LinearSys::dynamics_impl(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. whether x is one point
    const bool vector = x.shape().size() == 1;
    // 2. the state part on the columns of the points
    Tensor f = A().matmul(aux_columns(x));
    // 3. the input part, with one input for all points or one per point
    if (B_ && u) {
        f = f + B_->matmul(aux_columns(*u));
    }
    // 4. the constant offset
    if (c_) {
        f = f + c_->expand_dims(-1);
    }
    // 5. the values in the shape of x
    return vector ? f.squeeze(-1) : f.matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
