// eigh - the eigh of Tensor
//
// Syntax:
//           res = T.eigh();
//
// Inputs:
//           -
//
// Outputs:
//           res - a std::pair<Tensor, Tensor>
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
#include "global/tensor/private/priv_fix_columns.h"
#include "global/tensor/private/priv_flip_signs.h"
#include "global/tensor/private/priv_require_matrix.h"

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

std::pair<Tensor, Tensor> Tensor::eigh() const {
    // 1. a matrix is needed
    priv_require_matrix(*this, "eigh");
    // 2. the eigenvalues and eigenvectors by the backend
    const auto [w, v] = impl_->eigh();
    // 3. the eigenvectors as a tensor
    const Tensor V(v);
    // 4. the eigenvectors with the sign fixed
    return {Tensor(w), priv_fix_columns(V, V).first};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
