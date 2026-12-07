// priv_rpow - a helper of the functions of Expr that several files share
//
// See also: priv_rpow.cpp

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

/// a^p for a real exponent: increasing for p > 0 on a >= 0, decreasing for p < 0 on a > 0.
Range priv_rpow(const Range &a, double p);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
