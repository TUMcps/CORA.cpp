// squeeze - a tensor without an axis of size 1
//
// The axis is removed and the other axes keep their order, so the entries stay. An axis of another
// size or a nonexistent axis raises Error::wrong_value.
//
// Syntax:
//           S = T.squeeze(axis);
//
// Inputs:
//           T - a tensor (..., 1, ...) with the size 1 along the axis
//           axis - the axis, negative counts from the end
//
// Outputs:
//           S - the squeezed tensor (...), the shape of T without that axis
//
// See also: expand_dims, reshape

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdlib>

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
