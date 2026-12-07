// squeeze - the squeeze of Tensor
//
// Syntax:
//           res = T.squeeze(axis);
//
// Inputs:
//           axis - a int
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

Tensor Tensor::squeeze(int axis) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "squeeze");
    // 2. the axis must have size 1
    if (shape()[a] != 1) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::squeeze: the axis is not 1");
    }
    // 3. the shape without it
    Shape s;
    // 4. every other axis stays
    for (int d = 0; d < ndim(); ++d) {
        if (d != a) {
            s.push_back(shape()[d]);
        }
    }
    // 5. result
    return reshape(s);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
