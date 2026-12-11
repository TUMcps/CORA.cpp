// priv_require_matrix - the refusal of a tensor that is no matrix
//
// Syntax:
//           priv_require_matrix(t, op);
//
// Inputs:
//           t - the tensor, a matrix (..., n, m)
//           op - the name of the operation, for the message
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
#include <string>

namespace cora {


// ===========================================  MAIN  =========================================== //

/// Refuses a tensor of less than two axes: `op` needs a matrix (..., n, m).
void priv_require_matrix(const Tensor &t, const char *op) {
    // 1. no matrix without two axes
    if (t.ndim() < 2) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("CoraTensor::") + op + ": needs a matrix (..., n, m)");
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
