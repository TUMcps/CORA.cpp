// dynamics_columns - the dynamics_columns of NonlinearSys
//
// Syntax:
//           res = N.dynamics_columns(x, u);
//
// Inputs:
//           x - a Tensor
//           u - a std::optional<Tensor>
//
// Outputs:
//           res - a Tensor
//
// See also: nonlinear_sys

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_is_matrix.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <optional>
#include <string>


using namespace cora::tensor;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::dynamics_columns are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, int64_t m, const std::optional<Tensor> &u) {
    if (!(priv_is_matrix(x, n, -1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "dynamics: the points must be columns (" + std::to_string(n) + ", N), got " +
                      (x.defined() ? shape_text(x.shape()) : std::string("none")));
    }
    if (!(m == 0 || (u && (priv_is_matrix(*u, m, x.shape()[1]) || priv_is_matrix(*u, m, 1))))) {
        CORA_FAIL(Error::dimension_mismatch, "dynamics: the inputs must be columns (" +
                                                 std::to_string(m) + ", N) or one column (" +
                                                 std::to_string(m) + ", 1)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// f at the columns of x: every variable is a column of N numbers, evaluated elementwise.
Tensor NonlinearSys::dynamics_columns(const Tensor &x, const std::optional<Tensor> &u) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x, n_, m_, u);
    }

    // 1. the dynamics of the columns
    return Tensor::concat(Expr::eval_tensor(f_, variables(x, u)), -1).matrix_transpose();
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
