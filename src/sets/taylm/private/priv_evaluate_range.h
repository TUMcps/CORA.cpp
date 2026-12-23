// priv_evaluate_range - an operation of an expression on the ranges of its Taylor models
//
// Syntax:
//           Taylm T = priv_evaluate_range(v, a, b);
//
// Inputs:
//           v - the node of the expression
//           a - the model of its first operand
//           b - the model of its second operand, or nullptr
//
// Outputs:
//           T - the constant model that holds the range of the operation
//
// See also: priv_evaluate_range.cpp, evaluate

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/sets/taylm/taylm.h"

namespace cora::sets {

/// The operation v on the ranges of the models a and b, as a model of a's variables and order.
Taylm priv_evaluate_range(const tensor::ExprView &v, const Taylm &a, const Taylm *b);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
