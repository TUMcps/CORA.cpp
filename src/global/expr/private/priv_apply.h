// priv_apply - the value and the range of one node of an expression from those of its operands
//
// See also: priv_apply.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/evalPoint

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_node.h"

#include <cmath>

namespace cora::tensor {

/// The value of a node from the values of its operands.
Tensor priv_apply(const Expr::Node &n, const Tensor &a, const Tensor &b);

/// The same over intervals.
Range priv_apply(const Expr::Node &n, const Range &a, const Range &b);

/// The range of a node whose operation the trees of priv_dyn_expr lack.
Range priv_apply_outside(const Expr::Node &n, const Range &a);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
