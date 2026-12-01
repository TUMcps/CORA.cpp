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

// Authors:       Tobias Ladner, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   18-November-2026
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
    const int a = detail::axis_of(axis, ndim(), "squeeze");
    if (shape()[a] != 1) CORA_FAIL(Error::wrong_value, "CoraTensor::squeeze: the axis is not 1");
    Shape s;
    for (int d = 0; d < ndim(); ++d)
        if (d != a) s.push_back(shape()[d]);
    return reshape(s);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
