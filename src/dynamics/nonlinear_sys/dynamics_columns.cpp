// dynamics_columns - the dynamics f of a nonlinear system at points given as columns
//
// Every variable of f is a row of N numbers and f is evaluated elementwise; this is the evaluation
// that dynamics and linearize use.
//
// Unchecked: its callers (dynamics, simulate, linearize) refuse a point or input of another shape
// before they call it.
//
// Syntax:
//           f = sys.dynamics_columns(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the states, N points as columns (n, N)
//           u - the inputs, N columns (m, N) or one column (m, 1) for all points; none for a system
//             without inputs
//
// Outputs:
//           f - f(x, u), N columns (r, N)
//
// See also: dynamics

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <optional>


using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// f at the columns of x: every variable is a column of N numbers, evaluated elementwise.
Tensor NonlinearSys::dynamics_columns(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the dynamics of the columns (the points and inputs are checked by every caller)
    return Tensor::concat(Expr::eval_tensor(f_, variables(x, u)), -1).matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
