// priv_apply - a helper of the functions of Expr that several files share
//
// See also: priv_apply.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pow.h"
#include "global/expr/private/priv_power.h"
#include "global/expr/private/priv_rpow.h"
#include "global/expr/private/priv_tan.h"
#include "global/expr/private/priv_trig.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {

/// The value of a node from the values of its operands.
Tensor priv_apply(const Expr::Node &n, const Tensor &a, const Tensor &b);

/// The same over boxes.
Range priv_apply(const Expr::Node &n, const Range &a, const Range &b);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
