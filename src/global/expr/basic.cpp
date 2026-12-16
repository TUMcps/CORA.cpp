// basic - the small functions of Expr: accessors, shape queries and the elementary functions
//
// The elementary functions acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, log, sin, sinh,
// sqrt, tan and tanh each make one node of the expression tree; nothing is computed there.
// Evaluated on tensors, a node is the elementwise function. Over a range it is the interval
// operation of Interval of the same name, which checks the domain and raises Error::out_of_domain
// outside it, unless the function says otherwise. Each function below gives its derivative, as diff
// forms it, and its domain.
//
// See also: expr

// CORA.cpp only: the small members of the class and the elementary functions of expressions
// CORA.cpp: coracpp/expr/build

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_evaluator.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_prototype.h"

#include <cmath>
#include <vector>

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// =========================================  is_zero  ======================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// Whether the expression is the constant 0.
bool Expr::is_zero() const { return ExprMaker::is_const(*this, 0); }


// ==========================================  view  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The root of the tree for a walk over it: the operation, its constant (`value`: the number of a
/// constant, the real exponent of an rpow), its index (the variable of a var, the integer exponent
/// of a pow) and the operands `a` and `b` (empty where the operation has none).
ExprView Expr::view() const {
    const Node &n = *node_;
    return {n.op, n.value, n.index, n.a, n.b};
}


// =======================================  eval_tensor  ====================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// The first variable gives the constants their shape and backend.
Tensor Expr::eval_tensor(const std::vector<Tensor> &x) const {
    const Tensor like = priv_prototype(x);
    return Evaluator<Tensor>{x, like}(*this);
}


// ==========================================  acos  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The arccosine of an expression. Its derivative is -1 / sqrt(1 - a^2) times the derivative of a;
/// the domain is [-1, 1].
Expr acos(const Expr &a) { return ExprMaker::make(ExprOp::acos, a); }


// ==========================================  acosh  ========================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The inverse hyperbolic cosine of an expression. Its derivative is 1 / (sqrt(a - 1) sqrt(a + 1))
/// times the derivative of a; the domain is a >= 1.
Expr acosh(const Expr &a) { return ExprMaker::make(ExprOp::acosh, a); }


// ==========================================  asin  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The arcsine of an expression. Its derivative is 1 / sqrt(1 - a^2) times the derivative of a; the
/// domain is [-1, 1].
Expr asin(const Expr &a) { return ExprMaker::make(ExprOp::asin, a); }


// ==========================================  asinh  ========================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The inverse hyperbolic sine of an expression. Its derivative is 1 / sqrt(a^2 + 1) times the
/// derivative of a.
Expr asinh(const Expr &a) { return ExprMaker::make(ExprOp::asinh, a); }


// ==========================================  atan  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The arctangent of an expression. Its derivative is 1 / (a^2 + 1) times the derivative of a.
Expr atan(const Expr &a) { return ExprMaker::make(ExprOp::atan, a); }


// ==========================================  atanh  ========================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The inverse hyperbolic tangent of an expression. Its derivative is -1 / (a^2 - 1) times the
/// derivative of a; the domain is (-1, 1).
Expr atanh(const Expr &a) { return ExprMaker::make(ExprOp::atanh, a); }


// ===========================================  cos  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The cosine of an expression. Over a range, the values at the two ends moved to -1 or 1 where a
/// minimum or a maximum lies inside (a range of width 2 pi or more gives [-1, 1]). Its derivative
/// is -sin(a) times the derivative of a.
Expr cos(const Expr &a) { return ExprMaker::make(ExprOp::cos, a); }


// ==========================================  cosh  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      08-December-2026 (Tobias Ladner)

/// The hyperbolic cosine of an expression. Its derivative is sinh(a) times the derivative of a.
Expr cosh(const Expr &a) { return ExprMaker::make(ExprOp::cosh, a); }


// ===========================================  exp  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The exponential of an expression. Over a range, [exp(lo), exp(hi)]. Its derivative is exp(a)
/// times the derivative of a.
Expr exp(const Expr &a) { return ExprMaker::make(ExprOp::exp, a); }


// ===========================================  log  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The natural logarithm of an expression. Its derivative is 1 / a times the derivative of a; the
/// domain is a > 0.
Expr log(const Expr &a) { return ExprMaker::make(ExprOp::log, a); }


// ===========================================  sin  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The sine of an expression. Over a range, the values at the two ends moved to -1 or 1 where a
/// minimum or a maximum lies inside (a range of width 2 pi or more gives [-1, 1]). Its derivative
/// is cos(a) times the derivative of a.
Expr sin(const Expr &a) { return ExprMaker::make(ExprOp::sin, a); }


// ==========================================  sinh  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The hyperbolic sine of an expression. Its derivative is cosh(a) times the derivative of a.
Expr sinh(const Expr &a) { return ExprMaker::make(ExprOp::sinh, a); }


// ==========================================  sqrt  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The square root of an expression, the power a^(1/2): over a range the square roots of the
/// bounds, which needs a >= 0. Its derivative is 1/2 a^(-1/2) times the derivative of a.
Expr sqrt(const Expr &a) { return pow(a, 0.5); }


// ===========================================  tan  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The tangent of an expression. Over a range, [tan(lo), tan(hi)], increasing between the poles; a
/// range that holds a pole, or is as wide as pi, raises Error::out_of_domain. Its derivative is
/// 1 + tan(a)^2 times the derivative of a.
Expr tan(const Expr &a) { return ExprMaker::make(ExprOp::tan, a); }


// ==========================================  tanh  ========================================== //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The hyperbolic tangent of an expression. Its derivative is (1 - tanh(a)^2) times the derivative
/// of a.
Expr tanh(const Expr &a) { return ExprMaker::make(ExprOp::tanh, a); }

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
