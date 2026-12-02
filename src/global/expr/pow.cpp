// pow - the pow of Expr
//
// Syntax:
//           res = pow(a, n);
//           res = pow(a, p);
//
// Inputs:
//           a - an Expr
//           n - a int
//           p - a number
//
// Outputs:
//           res - an Expr
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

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

namespace cora {


// ===========================================  MAIN  =========================================== //

Expr pow(const Expr &a, int n) {
    if (n == 0) return Expr(1.0);
    if (n == 1) return a;
    return ExprMaker::make(ExprOp::pow, a, ExprMaker::make(ExprOp::constant), 0, n);
}

// An integer exponent is the integer power, whose range knows the sign of the base.
Expr pow(const Expr &a, double p) {
    if (p == std::round(p) && std::abs(p) < 1e9) return pow(a, static_cast<int>(p));
    if (ExprMaker::is_const(a)) return Expr(std::pow(ExprMaker::node(a).value, p));
    return ExprMaker::make(ExprOp::rpow, a, ExprMaker::make(ExprOp::constant), p);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
