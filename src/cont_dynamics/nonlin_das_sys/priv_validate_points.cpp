// priv_validate_points - the check of the points of an evaluation of a DAE system
//
// The states x are columns of the system's dimension (N columns, or one if columns is 1), the
// algebraic variables y as many columns, the inputs u as many columns or one.
//
// Raises Error::dimension_mismatch if a point has another shape.
//
// Syntax:
//           priv_validate_points(op, x, y, u, n, p, m, columns);
//
// Inputs:
//           op - the name of the operation, for the message
//           x - the states, expected as columns (n, N)
//           y - the algebraic variables, expected as columns (p, N)
//           u - the inputs, expected as columns (m, N) or one column (m, 1); unused if m is 0
//           n - the number of states
//           p - the number of algebraic variables
//           m - the number of inputs
//           columns - the number N of columns of x, or -1 for any
//
// Outputs:
//           none - the function returns normally if the points have the expected shapes
//
// See also: nonlin_das_sys

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: a member of NonlinDASys, split from nonlin_das_sys.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/nonlin_das_sys/private/priv_validate_points.h"
#include "cont_dynamics/nonlin_das_sys/private/priv_is_matrix.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <string>


namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of priv_validate_points are wrong.
void aux_check_inputs(const Tensor &x, int64_t n, int64_t columns, const char *op, const Tensor &y,
                      int64_t p, int64_t m, const Tensor &u) {
    if (!(priv_is_matrix(x, n, columns))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) + ": the states must be columns (" +
                                                 std::to_string(n) + ", " +
                                                 (columns < 0 ? "N" : "1") + ")");
    }
    if (!(priv_is_matrix(y, p, x.shape()[1]))) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(op) +
                      ": the algebraic variables must have as many columns as the "
                      "states, (" +
                      std::to_string(p) + ", N)");
    }
    if (!(m == 0 || priv_is_matrix(u, m, x.shape()[1]) || priv_is_matrix(u, m, 1))) {
        CORA_FAIL(Error::dimension_mismatch, std::string(op) + ": the inputs must be columns (" +
                                                 std::to_string(m) + ", N) or one column (" +
                                                 std::to_string(m) + ", 1)");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// The checks of the points of an evaluation: the columns x, y and the inputs u.
void priv_validate_points(const char *op, const Tensor &x, const Tensor &y, const Tensor &u,
                          int64_t n, int64_t p, int64_t m, int64_t columns) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(x, n, columns, op, y, p, m, u);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
