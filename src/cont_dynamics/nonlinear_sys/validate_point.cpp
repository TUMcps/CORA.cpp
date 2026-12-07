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

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   10-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of NonlinearSys, split from nonlinear_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlinear_sys/private/priv_is_matrix.h"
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

/// The message of a point that is not a column (n, 1) of the system's dimension.
std::string aux_column_message(const Tensor &x, int64_t n, const std::string &what) {
    return what + " must be a column (" + std::to_string(n) + ", 1), got the shape " +
           shape_text(x.shape());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of NonlinearSys::validate_point are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, const char *op, int64_t m,
                      const std::optional<Tensor> &u) {
    if (!(priv_is_matrix(x, n, 1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  aux_column_message(x, n, std::string(op) + ": the point"));
    }
    if (!(m == 0 || (u && priv_is_matrix(*u, m, 1)))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(op) + ": the input must be a column (" + std::to_string(m) + ", 1)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void NonlinearSys::validate_point(const char *op, const Tensor &x,
                                  const std::optional<Tensor> &u) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(x, n_, op, m_, u);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
