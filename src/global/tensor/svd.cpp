// svd - the svd of Tensor
//
// Syntax:
//           res = T.svd();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::array<Tensor, 3>
//
// See also: tensor

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Tensor, split from tensor.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "global/tensor/private/priv_fix_columns.h"
#include "global/tensor/private/priv_require_matrix.h"

#include <array>
#include <cmath>
#include <cstdlib>

namespace cora {


// ===========================================  MAIN  =========================================== //

std::array<Tensor, 3> Tensor::svd() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "svd");
    // 2. the backend factors
    const auto [u, s, v] = impl_->svd();
    // 3. the signs of the singular vectors fixed
    const auto [U, V] = priv_fix_columns(Tensor(u), Tensor(v));
    // 4. result
    return {U, Tensor(s), V};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
