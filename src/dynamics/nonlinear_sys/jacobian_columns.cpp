// jacobian_columns - the Jacobians of f at a point given as columns, unchecked
//
// The blocks of the Jacobian over z = (x, u): the first n columns for the states, the last m for
// the inputs. The callers (jacobian, linearize) check the shapes.
//
// Syntax:
//           J = sys.jacobian_columns(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the point of the states as a column (n, 1)
//           u - the point of the inputs as a column (m, 1); none for a system without inputs
//
// Outputs:
//           J - the Jacobians: J.x = df/dx (r, n), J.u = df/du (r, m), J.y undefined
//
// See also: jacobian, linearize

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"

#include <optional>


using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

// A and B are the first n and the last m columns of the Jacobian over z.
Jacobians NonlinearSys::jacobian_columns(const Tensor &x, const std::optional<Tensor> &u) const {
    // 1. the Jacobian of the columns
    const Tensor J = Expr::eval_matrix(jacobian_, 0, r_, n_ + m_, variables(x, u), x);
    // 2. its blocks for the states and the inputs
    return {J.slice(-1, 0, n_), m_ == 0 ? x.zeros_like({r_, 0}) : J.slice(-1, n_, n_ + m_),
            Tensor()};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
