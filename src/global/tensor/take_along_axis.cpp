// take_along_axis - one entry per position, at an index given for that position
//
// Entry (i, j, ...) of the result is the entry of T at the same position, with the index along the
// axis replaced by idx(i, j, ...). The other axes of idx broadcast against those of T. An index
// outside the axis raises Error::wrong_value, as does an idx of another rank than T. The indices
// share backend, device and dtype with T and carry no gradient.
//
// Syntax:
//           R = T.take_along_axis(idx, axis);
//
// Inputs:
//           T - a tensor (..., n, ...) of any shape
//           idx - the positions along the axis (..., k, ...), integer values, of the rank of T
//           axis - the axis, negative counts from the end
//
// Outputs:
//           R - the entries (..., k, ...), of the shape of idx broadcast with T
//
// See also: take, argsort, sort

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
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

Tensor Tensor::take_along_axis(const Tensor &idx, int axis) const {
    // 1. both are on one backend
    detail::check_pair(*this, idx, "take_along_axis");
    // 2. the indices have the rank of the tensor
    if (idx.ndim() != ndim()) {
        CORA_FAIL(Error::wrong_value,
                  "CoraTensor::take_along_axis: the indices need the rank of the tensor");
    }
    // 3. the axis, counted from the back if negative
    const int a = detail::axis_of(axis, ndim(), "take_along_axis");
    // 4. the backend takes the entries
    return Tensor(impl_->take_along_axis(*idx.detach().impl_, a));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
