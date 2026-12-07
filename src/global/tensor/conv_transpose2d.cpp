// conv_transpose2d - the conv_transpose2d of Tensor
//
// Syntax:
//           res = T.conv_transpose2d(kernel, size_);
//           res = T.conv_transpose2d(kernel, size_, spec);
//
// Inputs:
//           kernel - a Tensor
//           size_ - a std::array<int64_t, 2>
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

Tensor Tensor::conv_transpose2d(const Tensor &kernel, const std::array<int64_t, 2> &size_,
                                const ConvSpec &spec) const {
    // 1. input, kernel and spec fit together
    priv_check_conv(*this, kernel, spec, true);
    // 2. the height that a convolution of the given size would output
    const int64_t Ho = priv_conv_out(size_[0], kernel.size(2), spec, 0);
    // 3. the width that a convolution of the given size would output
    const int64_t Wo = priv_conv_out(size_[1], kernel.size(3), spec, 1);
    // 4. the input is the convolution's output of the given size
    if (size_[0] < 1 || size_[1] < 1 || Ho != size(2) || Wo != size(3)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::conv_transpose2d: the rows are not the convolution's outputs of "
                  "an input of the given size");
    }
    // 5. the backend transposes the convolution
    return Tensor(impl_->conv_transpose2d(*kernel.impl_, size_, spec));
}

Tensor::Ptr Tensor::Impl::conv_transpose2d(const Impl &kernel, const std::array<int64_t, 2> &size,
                                           const ConvSpec &spec) const {
    // 1. the transposed convolution by scattering patches
    return derived::conv_transpose2d(Tensor(self()), Tensor(kernel.self()), size, spec).ptr();
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
