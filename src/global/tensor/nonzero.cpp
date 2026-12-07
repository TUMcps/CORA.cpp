// nonzero - the nonzero of Tensor
//
// Syntax:
//           res = T.nonzero();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::vector<int64_t>
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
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

std::vector<int64_t> Tensor::nonzero() const {
    // 1. the operation has no gradient
    const std::vector<double> values = detail::without_gradient(TensorOp::nonzero, *this).data();
    // 2. the positions of the nonzero entries
    std::vector<int64_t> at;
    // 3. every entry
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (values[i] != 0) {
            at.push_back(static_cast<int64_t>(i));
        }
    }
    // 4. result
    return at;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
