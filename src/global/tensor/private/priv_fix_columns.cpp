// priv_fix_columns - a helper of the functions of Tensor that several files share
//
// See also: priv_fix_columns.h

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/tensor/private/priv_fix_columns.h"

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"
#include "global/tensor/private/priv_flip_signs.h"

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

/// Columns of U (and V) flipped so the entry of largest magnitude of each column of U is
/// positive: the sign convention that makes svd and eigh unique.
std::pair<Tensor, Tensor> priv_fix_columns(const Tensor &U, const Tensor &V) {
    const Tensor fixed = U.detach();
    const Tensor at = fixed.abs().argmax(-2, true);
    const Tensor s = priv_flip_signs(fixed.take_along_axis(at, -2));
    return {U.multiply(s), V.multiply(s)};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
