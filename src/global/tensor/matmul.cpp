// matmul - the matrix product of two tensors
//
// The last two axes are the matrices, (..., n, k) times (..., k, m); the batch axes broadcast as in
// NumPy. A tensor of fewer than two axes or different inner sizes raises Error::dimension_mismatch.
// The operands must share backend, device and dtype. The sums differ in rounding: lean nests them
// to the right from zero as the CORALean oracle does, eigen uses Eigen's product kernel, torch
// libtorch's; they agree up to the rounding of a sum (ops.def).
//
// Syntax:
//           R = T.matmul(o);
//
// Inputs:
//           T - matrices (..., n, k)
//           o - matrices (..., k, m); its batch broadcasts with that of T
//
// Outputs:
//           R - the products (..., n, m)
//
// See also: solve, kron, tensor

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

Tensor Tensor::matmul(const Tensor &o) const {
    // 1. both operands are on one backend
    detail::check_pair(*this, o, "matmul");
    // 2. the backend multiplies
    return Tensor(impl_->matmul(*o.impl_));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
