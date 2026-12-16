// hessian - the Hessians of the components of f at a point
//
// The matrix of the i-th component is the matrix of second derivatives d2 f_i / dz_j dz_k over the
// variables z = (x, u), evaluated at the point.
//
// Raises Error::dimension_mismatch if x or u is no vector of the system's dimension.
//
// Syntax:
//           H = sys.hessian(x);
//           H = sys.hessian(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the point of the states (n)
//           u - the point of the inputs (m); optional, none for a system without inputs
//
// Outputs:
//           H - r matrices (n + m, n + m), one per component of f
//
// See also: jacobian, hessian_enclosure

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp
// CORA.cpp: coracpp/nonlinearSys/derivative_evaluation

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>


using namespace cora::tensor;

namespace cora::dynamics {


// ===========================================  MAIN  =========================================== //

std::vector<Tensor> NonlinearSys::hessian(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        validate_vectors(x, u);
    }

    // 1. the number of variables
    const int64_t d = n_ + m_;
    // 2. the point is one column of the evaluation
    const Tensor xc = x.expand_dims(-1);
    // 3. the input as a column
    const std::optional<Tensor> uc = u ? std::optional<Tensor>(u->expand_dims(-1)) : std::nullopt;
    // 4. the variables
    const std::vector<Tensor> z = variables(xc, uc);
    // 5. the Hessians
    std::vector<Tensor> out;
    // 6. room for one per output
    out.reserve(std::size_t(r_));
    // 7. the Hessian of each output
    for (int64_t i = 0; i < r_; ++i) {
        out.push_back(Expr::eval_matrix(hessian_, std::size_t(i * d * d), d, d, z, xc));
    }
    // 8. the Hessians
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
