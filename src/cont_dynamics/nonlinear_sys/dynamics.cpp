// dynamics - the dynamics f of a nonlinear system at points
//
// Evaluates f(x, u) at one point or at N points. The rows of the points are the columns of
// dynamics_columns, so the result is exact up to a transposition.
//
// Error::dimension_mismatch is raised if x or u has another shape (with input checks on).
//
// Syntax:
//           f = sys.dynamics(x);
//           f = sys.dynamics(x, u);
//
// Inputs:
//           sys - a nonlinear system with n states, m inputs and r components of f
//           x - the states, N points (N, n) or one point (n)
//           u - the inputs, N rows (N, m) or one input (m) for all points; none for a system
//             without inputs
//
// Outputs:
//           f - f(x, u), (N, r) for N points or (r) for one point
//
// See also: dynamics_columns, jacobian, hessian

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::dynamics are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, int64_t m, const std::optional<Tensor> &u) {
    if (!(x.defined() && (x.shape().size() == 1 || x.shape().size() == 2) &&
          x.shape().back() == n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dynamics: the points must be rows (N, " + std::to_string(n) + ") or a vector (" +
                      std::to_string(n) + "), got " +
                      (x.defined() ? shape_text(x.shape()) : std::string("none")));
    }
    if (!(m == 0 || (u && u->defined() && (u->shape().size() == 1 || u->shape().size() == 2) &&
                     u->shape().back() == m))) {
        CORA_FAIL(Error::dimension_mismatch, "dynamics: the inputs must be rows (N, " +
                                                 std::to_string(m) + ") or a vector (" +
                                                 std::to_string(m) + ")");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The rows of the points run through the columns of CORA: a transpose is exact.
Tensor NonlinearSys::dynamics(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, n_, m_, u);
    }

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
