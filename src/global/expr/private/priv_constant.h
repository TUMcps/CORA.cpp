// priv_constant - a helper of the functions of Expr that several files share
//
// See also: priv_constant.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {

/// A tensor of the shape and backend of `like` filled with `value`; without `like` (a constant
/// with no state to follow), a 1x1 one on the current backend.
CORA_FROM_NUMBERS Tensor priv_constant(const Tensor &like, double value);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
