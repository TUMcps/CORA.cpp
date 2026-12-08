// solve - the solution of linear systems A X = B
//
// The matrices of A and B are paired by their batch axes, which broadcast as in NumPy. eigen and
// lean solve by LU decomposition with partial pivoting per matrix (as LAPACK's gesv), torch by
// libtorch's solver; they agree up to the rounding of a matrix norm (ops.def). The operands must
// share backend, device and dtype. A tensor of fewer than two axes, a matrix A that is not square
// or B with other rows than A raises Error::dimension_mismatch (eigen and lean).
//
// Syntax:
//           X = A.solve(B);
//
// Inputs:
//           A - invertible matrices (..., n, n)
//           B - right-hand sides (..., n, k); its batch broadcasts with that of A
//
// Outputs:
//           X - the solutions (..., n, k)
//
// See also: inv, lstsq, matmul

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

// The batches of A and B broadcast.
Tensor Tensor::solve(const Tensor &B) const {
    // 1. both operands are on one backend
    detail::check_pair(*this, B, "solve");
    // 2. the backend solves
    return Tensor(impl_->solve(*B.impl_));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
