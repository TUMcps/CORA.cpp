// derived_sort - the sort of derived
//
// Syntax:
//           res = T.derived_sort(x, axis, descending);
//
// Inputs:
//           x - a Tensor
//           axis - a int
//           descending - a bool
//
// Outputs:
//           res - a Tensor
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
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

// The order on detached values; the values themselves keep their gradients.
Tensor derived::sort(const Tensor &x, int axis, bool descending) {
    // 1. the entries in the order of their sorting indices
    return x.take_along_axis(x.detach().argsort(axis, descending), axis);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
