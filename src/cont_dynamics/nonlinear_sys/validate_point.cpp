// validate_point - the validate_point of NonlinearSys
//
// Syntax:
//           N.validate_point(op, x, u);
//
// Inputs:
//           op - a char
//           x - a Tensor
//           u - a std::optional<Tensor>
//
// Outputs:
//           -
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The message of a point that is not a column (n, 1) of the system's dimension.
std::string aux_column_message(const Tensor &x, int64_t n, const std::string &what) {
    return what + " must be a column (" + std::to_string(n) + ", 1), got the shape " +
           shape_text(x.shape());
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSys::validate_point(const char *op, const Tensor &x,
                                  const std::optional<Tensor> &u) const {
    detail::Validation checks; // ---
    CORA_CHECK(priv_is_matrix(x, n_, 1), Error::dimension_mismatch,
               [&] { return aux_column_message(x, n_, std::string(op) + ": the point"); });
    CORA_CHECK(m_ == 0 || (u && priv_is_matrix(*u, m_, 1)), Error::dimension_mismatch, [&] {
        return std::string(op) + ": the input must be a column (" + std::to_string(m_) + ", 1)";
    });
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
