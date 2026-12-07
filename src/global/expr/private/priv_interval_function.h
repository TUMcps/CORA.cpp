// priv_interval_function - a helper of the functions of Expr that several files share
//
// See also: priv_interval_function.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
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

/// The range of an elementary function over the range a, as the box operation of CORA's interval
/// (so the domain checks, the monotone branches and the oracle-checked rounding are its).
Range priv_interval_function(sets::Interval (sets::Interval::*function)() const, const Range &a);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
