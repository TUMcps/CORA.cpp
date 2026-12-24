// operators - the operators of expressions
//
// Every operator folds constants (0 + x, x - 0, 1 * x, 2 * 3, x / 1, -(3); two constants only where
// the result is exact), which keeps derivatives small; a quotient by the constant 0 raises
// Error::out_of_domain.
//
// Syntax:
//           E = a + b;
//           E = a - b;
//           E = a * b;
//           E = a / b;
//           E = -a;
//
// Inputs:
//           a - an expression
//           b - an expression
//
// Outputs:
//           E - the expression of the result
//
// See also: plus, times, rdivide, square

// CORA.cpp only: the operators forward to the named operations
// CORALean: Global/ExprFloat.lean
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// Every operation folds constants (0 + x, 1 * x, 2 * 3) where exact, which keeps derivatives small.

Expr operator+(const Expr &a, const Expr &b) { return plus(a, b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The difference of two expressions.
Expr operator-(const Expr &a, const Expr &b) {
    if (ExprMaker::is_const(b, 0)) {
        return a;
    }
    if (ExprMaker::subtracts_exactly(a, b)) {
        return Expr(ExprMaker::node(a).value - ExprMaker::node(b).value);
    }
    return ExprMaker::make(ExprOp::sub, a, b);
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The product of two expressions.
Expr operator*(const Expr &a, const Expr &b) { return times(a, b); }


// ========================================  operator/  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      04-December-2026 (Tobias Ladner)

// Dividing by the constant 0 is an error here; a range around 0 is one in enclose.

Expr operator/(const Expr &a, const Expr &b) { return rdivide(a, b); }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The negated expression.
Expr operator-(const Expr &a) {
    if (ExprMaker::is_const(a)) {
        return Expr(-ExprMaker::node(a).value);
    }
    return ExprMaker::make(ExprOp::neg, a);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
