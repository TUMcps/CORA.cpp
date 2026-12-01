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

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_is_matrix.h"
#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

// f at the columns of x: every variable is a column of N numbers, evaluated elementwise.
Tensor NonlinearSys::dynamics_columns(const Tensor &x, const std::optional<Tensor> &u) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(priv_is_matrix(x, n_, -1), Error::dimension_mismatch, [&] {
        return "dynamics: the points must be columns (" + std::to_string(n_) + ", N), got " +
               (x.defined() ? shape_text(x.shape()) : std::string("none"));
    });
    CORA_CHECK(m_ == 0 ||
                   (u && (priv_is_matrix(*u, m_, x.shape()[1]) || priv_is_matrix(*u, m_, 1))),
               Error::dimension_mismatch, [&] {
                   return "dynamics: the inputs must be columns (" + std::to_string(m_) +
                          ", N) or one column (" + std::to_string(m_) + ", 1)";
               });
    // end of input checks ---

    return Tensor::concat(Expr::eval_tensor(f_, variables(x, u)), -1).matrix_transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
