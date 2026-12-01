// priv_validate_points - a helper of the functions of NonlinDASys that checks its input
//
// Syntax:
//           priv_validate_points(op, x, y, u, n, p, m, columns);
//
// Inputs:
//           op - a char
//           x - a Tensor
//           y - a Tensor
//           u - a Tensor
//           n - a int64_t
//           p - a int64_t
//           m - a int64_t
//           columns - a int64_t
//
// Outputs:
//           -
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
#include "cora/cont_dynamics/nonlin_das_sys/nonlin_das_sys.h"

#include <mutex>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// The checks of the points of an evaluation: the columns x, y and the inputs u.
void priv_validate_points(const char *op, const Tensor &x, const Tensor &y, const Tensor &u,
                          int64_t n, int64_t p, int64_t m, int64_t columns) {
    detail::Validation checks; // ---
    CORA_CHECK(priv_is_matrix(x, n, columns), Error::dimension_mismatch, [&] {
        return std::string(op) + ": the states must be columns (" + std::to_string(n) + ", " +
               (columns < 0 ? "N" : "1") + ")";
    });
    CORA_CHECK(priv_is_matrix(y, p, x.shape()[1]), Error::dimension_mismatch, [&] {
        return std::string(op) +
               ": the algebraic variables must have as many columns as the "
               "states, (" +
               std::to_string(p) + ", N)";
    });
    CORA_CHECK(m == 0 || priv_is_matrix(u, m, x.shape()[1]) || priv_is_matrix(u, m, 1),
               Error::dimension_mismatch, [&] {
                   return std::string(op) + ": the inputs must be columns (" + std::to_string(m) +
                          ", N) or one column (" + std::to_string(m) + ", 1)";
               });
    // end of input checks ---
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
