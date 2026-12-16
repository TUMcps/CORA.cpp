// priv_node - the type Expr::Node of Expr, which several files use
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

namespace cora::tensor {

struct Expr::Node {
    ExprOp op;
    double value = 0; // Const: the value; Rpow: the real exponent
    int index = 0;    // Var: the variable; Pow: the integer exponent
    Expr a, b;        // the operands
};

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
