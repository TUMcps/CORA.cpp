// nonzero - the positions of the nonzero entries of a tensor
//
// The row-major flat indices, ascending, as host numbers; there is no gradient: a tensor that needs
// gradients is detached first, with a warning once per process (Error::not_supported under
// GradientsScope). A NaN counts as nonzero.
//
// Syntax:
//           at = T.nonzero();
//
// Inputs:
//           T - a tensor of any shape
//
// Outputs:
//           at - the flat indices of the nonzero entries, 0 to numel - 1
//
// See also: any, count_nonzero

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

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
