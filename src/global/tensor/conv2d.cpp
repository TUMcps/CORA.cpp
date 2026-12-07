// conv2d - the conv2d of Tensor
//
// Syntax:
//           res = T.conv2d(kernel);
//           res = T.conv2d(kernel, spec);
//
// Inputs:
//           kernel - a Tensor
//           spec - a ConvSpec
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
#include "global/tensor/private/priv_check_conv.h"
#include "global/tensor/private/priv_conv_out.h"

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

Tensor Tensor::conv2d(const Tensor &kernel, const ConvSpec &spec) const {
    // 1. input, kernel and spec fit together
    priv_check_conv(*this, kernel, spec, false);
    // 2. the output height
    const int64_t Ho = priv_conv_out(size(2), kernel.size(2), spec, 0);
    // 3. the output width
    const int64_t Wo = priv_conv_out(size(3), kernel.size(3), spec, 1);
    // 4. the output has at least one pixel
    if (Ho < 1 || Wo < 1) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::conv2d: the output has no pixel");
    }
    // 5. the backend convolves
    return Tensor(impl_->conv2d(*kernel.impl_, spec));
}

// the convolutions by their patches
Tensor::Ptr Tensor::Impl::conv2d(const Impl &kernel, const ConvSpec &spec) const {
    // 1. the convolution by gathering patches
    return derived::conv2d(Tensor(self()), Tensor(kernel.self()), spec).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
