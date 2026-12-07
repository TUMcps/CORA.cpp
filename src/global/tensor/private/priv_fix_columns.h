// priv_fix_columns - a helper of the functions of Tensor that several files share
//
// See also: priv_fix_columns.cpp

// Authors:       Claude Sonnet 5.5
// Written:       01-October-2026
// Last update:   23-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace cora {

/// Columns of U (and V) flipped so the entry of largest magnitude of each column of U is
/// positive: the sign convention that makes svd and eigh unique.
std::pair<Tensor, Tensor> priv_fix_columns(const Tensor &U, const Tensor &V);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
