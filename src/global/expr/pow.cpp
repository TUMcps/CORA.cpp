// pow - the power of an expression: an integer or a real power
//
// An integer exponent n (also a real one that is integral with |p| < 1e9) gives a^n: a^0 is the
// constant 1 and a^1 is a, otherwise a node that holds n. Its range knows the sign of the base: an
// even power of a range that holds 0 starts at 0, and a negative power needs a range without 0
// (Error::out_of_domain). Any other real exponent p gives the constant if a is a constant, else a
// node that evaluates a^p on tensors (the square root for p = 1/2) and over a range needs a > 0, or
// a >= 0 for p > 0, else Error::out_of_domain.
//
// Syntax:
//           b = pow(a, n);
//           b = pow(a, p);
//
// Inputs:
//           a - an expression, the base
//           n - the exponent, an integer
//           p - the exponent, a real number
//
// Outputs:
//           b - the expression a^n or a^p
//
// See also: sqrt, square, exp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <cmath>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

Expr pow(const Expr &a, int n) {
    // 1. a^0 is 1
    if (n == 0) {
        return Expr(1.0);
    }
    // 2. a^1 is a
    if (n == 1) {
        return a;
    }
    // 3. else a power node
    return ExprMaker::make(ExprOp::pow, a, ExprMaker::make(ExprOp::constant), 0, n);
}

// An integer exponent is the integer power, whose range knows the sign of the base.
Expr pow(const Expr &a, double p) {
    // 1. an integral exponent is an integer power
    if (p == std::round(p) && std::abs(p) < 1e9) {
        return pow(a, static_cast<int>(p));
    }
    // 2. a constant base is evaluated
    if (ExprMaker::is_const(a)) {
        return Expr(std::pow(ExprMaker::node(a).value, p));
    }
    // 3. else a real power node
    return ExprMaker::make(ExprOp::rpow, a, ExprMaker::make(ExprOp::constant), p);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
