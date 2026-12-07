// diag - the diag of Tensor
//
// Syntax:
//           res = T.diag();
//
// Inputs:
//           -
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
#include "global/tensor/private/priv_text.h"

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

Tensor Tensor::diag() const {
    // 1. a column is needed
    if (ndim() < 2 || shape().back() != 1) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::diag: needs a column (..., n, 1), got " + priv_text(shape()));
    }
    // 2. the backend puts it on the diagonal
    return Tensor(impl_->diag());
}

Tensor::Ptr Tensor::Impl::diag() const { return derived::diag(Tensor(self())).ptr(); }

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
