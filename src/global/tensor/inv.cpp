// inv - the inverse of square matrices
//
// Solves A X = I with the identity of the size of A, so the sums and the failures are those of
// solve (eigen and lean raise Error::dimension_mismatch for a matrix that is not square).
//
// Syntax:
//           X = A.inv();
//
// Inputs:
//           A - invertible matrices (..., n, n)
//
// Outputs:
//           X - the inverses (..., n, n)
//
// See also: solve, pinv, lstsq

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::inv() const { return solve(eye_like(size(-1))); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
