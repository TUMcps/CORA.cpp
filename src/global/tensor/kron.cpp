// kron - the Kronecker product of two matrices
//
// Entry (i p + k, j q + l) is T(i, j) o(k, l). The batch axes of T and o broadcast. The operands
// must share backend, device and dtype; fewer than two axes raises Error::dimension_mismatch. The
// portable default derived::kron runs on every backend; the products are exact.
//
// Syntax:
//           K = T.kron(o);
//
// Inputs:
//           T - matrices (..., n, m)
//           o - matrices (..., p, q); its batch broadcasts with that of T
//
// Outputs:
//           K - the Kronecker products (..., n*p, m*q)
//
// See also: derived_kron, matmul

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

Tensor Tensor::kron(const Tensor &o) const {
    // 1. both operands are on one backend
    detail::check_pair(*this, o, "kron");
    // 2. the backend takes the product
    return Tensor(impl_->kron(*o.impl_));
}

Tensor::Ptr Tensor::Impl::kron(const Impl &o) const {
    // 1. the product from the derived operations
    return derived::kron(Tensor(self()), Tensor(o.self())).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
