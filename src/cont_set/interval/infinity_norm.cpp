// infinity_norm - the infinity norm of the largest matrix of an interval matrix, as CORA's infNorm
//
// The greatest infinity norm over the matrices of the set.
//
// Syntax:
//           Tensor n = A.infinity_norm();
//
// Inputs:
//           -
//
// Outputs:
//           n - the largest absolute row sum of abs(A), (..., 1, 1)
//
// See also: abs, norm, matmul

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Tobias Ladner
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/infNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Interval::infinity_norm() const {
    detail::InputChecks checks; // ---
    // end of input checks ---

    return abs().sup_matrix().matrix_norm(Tensor::Norm::inf).squeeze(-1).squeeze(-1);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
