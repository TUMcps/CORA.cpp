// kron - the kron of Tensor
//
// Syntax:
//           res = T.kron(o);
//
// Inputs:
//           o - a Tensor
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include "cora/global/backend/eigen.h"
#include "cora/global/backend/lean.h"
#ifdef CORACPP_TORCH
#include "cora/global/backend/torch.h"
#endif

#include "cora/global/tensor/tolerance.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <ostream>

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
