// dynamics - the dynamics of NonlinearSys
//
// Syntax:
//           res = N.dynamics(x, u);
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

#include "cont_dynamics/nonlinear_sys/private/priv_third_order.h"
#include "cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h"
#include "global/format.h"

#include <algorithm>
#include <array>
#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The rows of the points run through the columns of CORA: a transpose is exact.
Tensor NonlinearSys::dynamics(const Tensor &x, const std::optional<Tensor> &u) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(x.defined() && (x.shape().size() == 1 || x.shape().size() == 2) &&
                   x.shape().back() == n_,
               Error::dimension_mismatch, [&] {
                   return "dynamics: the points must be rows (N, " + std::to_string(n_) +
                          ") or a vector (" + std::to_string(n_) + "), got " +
                          (x.defined() ? shape_text(x.shape()) : std::string("none"));
               });
    CORA_CHECK(m_ == 0 ||
                   (u && u->defined() && (u->shape().size() == 1 || u->shape().size() == 2) &&
                    u->shape().back() == m_),
               Error::dimension_mismatch, [&] {
                   return "dynamics: the inputs must be rows (N, " + std::to_string(m_) +
                          ") or a vector (" + std::to_string(m_) + ")";
               });
    // end of input checks ---

    // a vector is one column, the rows of a matrix its columns
    const bool vector = x.shape().size() == 1;
    const auto columns = [](const Tensor &t) {
        return t.shape().size() == 1 ? t.expand_dims(-1) : t.matrix_transpose();
    };
    const Tensor f =
        dynamics_columns(columns(x), u ? std::optional<Tensor>(columns(*u)) : std::nullopt);
    return vector ? f.squeeze(-1) : f.matrix_transpose();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
