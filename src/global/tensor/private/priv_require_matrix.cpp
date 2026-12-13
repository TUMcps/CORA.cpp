// priv_require_matrix - the refusal of a tensor that is no matrix
//
// Syntax:
//           priv_require_matrix(t);
//           priv_require_matrix(t, where);
//
// Inputs:
//           t - the tensor, a matrix (..., n, m)
//           where - the place of the call, whose function the message names; optional (default:
//             the call)
//
// Outputs:
//           -
//
// See also: priv_require_matrix.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_require_matrix.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>
#include <source_location>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// Refuses a tensor of less than two axes: `op` needs a matrix (..., n, m).
void priv_require_matrix(const Tensor &t, const std::source_location &where) {
    // 1. no matrix without two axes
    if (t.ndim() < 2) {
        CORA_FAIL_AT(Error::dimension_mismatch, "needs a matrix (..., n, m)", where);
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
