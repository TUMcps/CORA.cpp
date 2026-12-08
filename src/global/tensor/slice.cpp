// slice - a range of a tensor along an axis, with a step
//
// Keeps the entries start, start + step, ... below stop along the axis: x[..., start:stop:step,
// ...]. A stop beyond the size is clamped to it, and a start beyond the size gives an empty slice.
// A negative start or a step below 1 raises Error::wrong_value, as does a nonexistent axis. The
// backends agree exactly.
//
// Syntax:
//           S = T.slice(axis, start, stop);
//           S = T.slice(axis, start, stop, step);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           axis - the axis, negative counts from the end
//           start - the first position kept, at least 0
//           stop - the end of the range, exclusive
//           step - the distance between the kept positions, at least 1; optional, default 1
//
// Outputs:
//           S - the slice (..., ceil((stop - start) / step), ...), T with that size along the axis
//
// See also: take, flip, tile

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

Tensor Tensor::slice(int axis, int64_t start, int64_t stop, int64_t step) const {
    // 1. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "slice");
    // 2. the size along the axis
    const int64_t len = shape()[a];
    // 3. the start and the step must be positive
    if (start < 0 || step < 1) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::slice: needs start >= 0 and step >= 1");
    }
    // 4. a start behind the end gives an empty slice
    start = std::min(start, len);
    // 5. the backend slices
    return Tensor(impl_->slice(a, start, std::max(start, std::min(stop, len)), step));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
