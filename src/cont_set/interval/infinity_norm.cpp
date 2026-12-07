// infinity_norm - the largest infinity norm of the matrices of an interval matrix
//
// The infinity norm of a matrix is its largest absolute row sum. The largest one over the set is
// that of the matrix of the larger absolute values, max(|inf|, |sup|).
//
// Syntax:
//           n = A.infinity_norm();
//
// Inputs:
//           A - an interval matrix with bounds (batch..., r, c)
//
// Outputs:
//           n - the largest of the infinity norms of the matrices in A (batch...)
//
// See also: abs, norm, matmul

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/infNorm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor Interval::infinity_norm() const {
    // check inputs
    InputChecks checks;

    // 1. the largest row sum
    return abs().sup_matrix().matrix_norm(Tensor::Norm::inf).squeeze(-1).squeeze(-1);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
