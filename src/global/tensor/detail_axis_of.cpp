// detail_axis_of - the axis_of of detail
//
// Syntax:
//           res = T.detail_axis_of(axis, rank, op);
//
// Inputs:
//           axis - a int
//           rank - a int64_t
//           op - a char
//
// Outputs:
//           res - a int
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

int detail::axis_of(int axis, int64_t rank, const char *op) {
    // 1. a negative axis counts from the back
    const int64_t a = axis < 0 ? axis + rank : axis;
    // 2. the axis must exist
    if (a < 0 || a >= rank) {
        CORA_FAIL(Error::wrong_value, std::string("CoraTensor::") + op + ": no axis " +
                                          std::to_string(axis) + " in a tensor of " +
                                          std::to_string(rank) + " axes");
    }
    // 3. result
    return static_cast<int>(a);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
