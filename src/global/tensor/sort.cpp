// sort - the sort of Tensor
//
// Syntax:
//           res = T.sort();
//           res = T.sort(axis);
//           res = T.sort(axis, descending);
//
// Inputs:
//           axis - a int
//           descending - a bool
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

// sort and topk are stable: equal entries keep their order.
Tensor Tensor::sort(int axis, bool descending) const {
    // 1. the backend sorts along the axis
    return Tensor(impl_->sort(detail::axis_of(axis, ndim(), "sort"), descending));
}

Tensor::Ptr Tensor::Impl::sort(int axis, bool descending) const {
    // 1. the entries in the order of their sorting indices
    return derived::sort(Tensor(self()), axis, descending).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
