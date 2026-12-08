// detail_check_pair - whether two tensors share backend, device and dtype
//
// Always on, whether the input checks are on or not: operands of two backends would be read as the
// wrong type. An undefined tensor or a difference raises Error::wrong_value; the message names the
// first difference of each (the backend, else the device, else the dtype).
//
// Syntax:
//           detail::check_pair(a, b, op);
//
// Inputs:
//           a - the first tensor
//           b - the second tensor
//           op - the name of the operation that is named in the error
//
// See also: axis_of, tensor

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_backend_name.h"

#include <cmath>
#include <cstdlib>
#include <string>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// "the eigen backend", "cuda:0", "float32": where a tensor differs from another.
std::string aux_place(const Tensor::Impl &a, const Tensor::Impl &b) {
    if (a.backend != b.backend) {
        return std::string("the ") + priv_backend_name(a.backend) + " backend";
    }
    if (a.device != b.device) {
        return a.device.name();
    }
    return dtype_name(a.dtype);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Always on, checks or not: operands of two backends would be read as the wrong type.
void detail::check_pair(const Tensor &a, const Tensor &b, const char *op) {
    // 1. both tensors must be defined
    if (!a.defined() || !b.defined()) {
        CORA_FAIL(Error::wrong_value, std::string("CoraTensor::") + op + ": an undefined tensor");
    }
    // 2. the places of the tensors
    const Tensor::Impl &x = a.impl(), &y = b.impl();
    // 3. on one backend, device and dtype they fit
    if (x.backend == y.backend && x.device == y.device && x.dtype == y.dtype) {
        return;
    }
    // 4. else the places are named in the error
    CORA_FAIL(Error::wrong_value, std::string("CoraTensor::") + op +
                                      ": expected all tensors on one backend, device and dtype, "
                                      "but the first is on " +
                                      aux_place(x, y) + " and the second on " + aux_place(y, x));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
