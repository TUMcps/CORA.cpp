// detail_check_pair - the check_pair of detail
//
// Syntax:
//           T.detail_check_pair(a, b, op);
//
// Inputs:
//           a - a Tensor
//           b - a Tensor
//           op - a char
//
// Outputs:
//           -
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
#include "global/tensor/private/priv_backend_name.h"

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
