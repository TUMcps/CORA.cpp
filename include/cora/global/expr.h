// expr - symbolic expressions of the state, the dynamics of a nonlinear system
//
// A dynamics function is written once on Expr and then differentiated symbolically, which gives
// the Jacobian and the Hessian of a nonlinear system, e.g. for the van der Pol oscillator
// f(x) = {x[1], (1 - x[0]*x[0])*x[1] - x[0]}.
// An expression is evaluated on tensors (elementwise, so one call handles a whole batch of
// points), or over an interval (an interval enclosure of its range); both stay differentiable.
//
// Syntax:
//           Expr x = Expr::var(0);
//           Expr f = sin(x) * x + 1;
//           f.diff(0).eval({0.5});
//           std::string text = f.to_string(name);
//
// See also: cora/dynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/build

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::tensor {
// Ranges ------------------------------------------------------------------------------------------

/// The interval [lo, hi] of every element of two tensors of one shape.
struct Range {
    /// The lower bound of the range.
    Tensor lo;
    /// The upper bound of the range.
    Tensor hi;

    /// An empty range.
    Range() = default;

    /// The range from the lower to the upper bound.
    Range(Tensor lower, Tensor upper) : lo(std::move(lower)), hi(std::move(upper)) {}
    /// The point range [p, p].
    explicit Range(const Tensor &p) : lo(p), hi(p) {}

    /// The midpoint of the range.
    Tensor mid() const { return (lo + hi) * 0.5; }

    /// The radius of the range.
    Tensor rad() const { return (hi - lo) * 0.5; }
};

/// The sum of two ranges.
Range operator+(const Range &a, const Range &b);

/// The difference of two ranges.
Range operator-(const Range &a, const Range &b);

/// The product of two ranges.
Range operator*(const Range &a, const Range &b);

/// The range scaled by a number.
Range operator*(const Range &a, double s);

/// The square of a range: one that contains 0 squares to [0, ...], not to [-..., ...].
Range square(const Range &a);


// Expressions -------------------------------------------------------------------------------------

/// The operation of a node of the tree (see Expr::view).
enum class ExprOp {
    /// A constant.
    constant,
    /// A variable.
    var,
    /// A sum.
    add,
    /// A difference.
    sub,
    /// A product.
    mul,
    /// A quotient.
    div,
    /// A negation.
    neg,
    /// A power with a constant exponent.
    pow,
    /// A power with a real constant exponent.
    rpow,
    /// The sine.
    sin,
    /// The cosine.
    cos,
    /// The tangent.
    tan,
    /// The exponential.
    exp,
    /// The natural logarithm.
    log,
    // the inverse functions
    asin,
    /// The arccosine.
    acos,
    /// The arctangent.
    atan,
    // the hyperbolic functions and their inverses
    sinh,
    /// The hyperbolic cosine.
    cosh,
    /// The hyperbolic tangent.
    tanh,
    /// The inverse hyperbolic sine.
    asinh,
    /// The inverse hyperbolic cosine.
    acosh,
    /// The inverse hyperbolic tangent.
    atanh
};

struct ExprView;

/// A symbolic expression of the state and the input, for the dynamics of a nonlinear system.
class Expr {
  public:
    struct Node; // the tree behind an expression

  private:
    // Data ----------------------------------------------------------------------------------------

    std::shared_ptr<const Node> node_;

  public:
    // Construction --------------------------------------------------------------------------------

    /// A constant.
    Expr(double value);


    // Basic ---------------------------------------------------------------------------------------

    /// The identity of the node: two expressions that share a subtree have the same id there.
    const void *id() const noexcept { return node_.get(); }


    // Operations ----------------------------------------------------------------------------------

    /// The derivative with respect to the i-th variable.
    Expr diff(int i) const;

    /// A range that contains every value of the expression over the interval x (one Range per
    /// variable, all of one shape); it is exact for a variable that occurs once.
    Range enclose(const std::vector<Range> &x) const;

    /// The ranges of all expressions over the interval x; a shared subexpression is enclosed once.
    static std::vector<Range> enclose(const std::vector<Expr> &exprs, const std::vector<Range> &x);

    /// As enclose, one entry per expression, in one pass over the nonzero ones; a zero is empty.
    static std::vector<std::optional<Range>> enclose_nonzero(const std::vector<Expr> &exprs,
                                                             const std::vector<Range> &x);

    /// The value at the point x (one number per variable), computed on the current backend.
    double eval(const std::vector<double> &x) const;

    /// The (rows, cols) matrix of the values at x of the expressions from `first` on, row by row;
    /// a zero entry stays a zero without an evaluation. `like` gives the backend of the zeros.
    static Tensor eval_matrix(const std::vector<Expr> &exprs, std::size_t first, int64_t rows,
                              int64_t cols, const std::vector<Tensor> &x, const Tensor &like);

    /// The value at x, one tensor per variable; all of one shape, and so is the result.
    Tensor eval_tensor(const std::vector<Tensor> &x) const;

    /// The values of all expressions at x; a subexpression they share is evaluated once.
    static std::vector<Tensor> eval_tensor(const std::vector<Expr> &exprs,
                                           const std::vector<Tensor> &x);

    /// The function of operand a that `op` names (sin, cos, tan, exp, log, asin, acos, atan, sinh,
    /// cosh, tanh, asinh, acosh or atanh).
    static Expr function(ExprOp op, const Expr &a);

    /// Whether the expression is the constant 0.
    bool is_zero() const;

    /// The tree as the JSON of the CORALean oracle: {"x":i} for a state, {"u":j} for an input (the
    /// variables from `states` on), {"const":text} with the text `number` gives,
    /// {"op":..,"args":..}. Throws for a power of a non-integer other than 1/2 (the square root).
    std::string to_json(int states, const std::function<std::string(double)> &number) const;

    /// The expression as text with the fewest parentheses, "(1 - x1^2)*x2 - x1": the operators
    /// + - * / ^, the functions by name, the shortest numbers; `name` names variable i.
    std::string to_string(const std::function<std::string(int)> &name) const;

    /// The i-th state variable, i = 0, 1, ...
    static Expr var(int i);

    /// The root of the tree for a walk over it: the operation, its constant (`value`: the number
    /// of a constant, the real exponent of an rpow), its index (the variable of a var, the integer
    /// exponent of a pow) and the operands `a` and `b` (empty where the operation has none).
    ExprView view() const;

  private:
    // Private -------------------------------------------------------------------------------------

    Expr() = default; // an empty operand of a node
    explicit Expr(std::shared_ptr<const Node> node) : node_(std::move(node)) {}

    friend struct ExprMaker; // builds the nodes (expr.cpp)
};


// Views of an expression --------------------------------------------------------------------------

/// One level of an expression tree.
struct ExprView {
    /// The operation of the node.
    ExprOp op;
    /// The value of a constant.
    double value;
    /// The index of a variable.
    int index;
    /// The first operand.
    Expr a;
    /// The second operand.
    Expr b;
};
/// The rows of X (n, N) as n tensors (N, 1), one per variable, as eval_tensor takes them.
std::vector<Tensor> variable_columns(const Tensor &X);

/// The sum, the product and the quotient of two expressions, with constants folded; the operators
/// call them.
Expr plus(const Expr &a, const Expr &b);

/// The elementwise product of two expressions.
Expr times(const Expr &a, const Expr &b);

/// The elementwise quotient of two expressions.
Expr rdivide(const Expr &a, const Expr &b);

/// The sum of two expressions.
Expr operator+(const Expr &a, const Expr &b);

/// The difference of two expressions.
Expr operator-(const Expr &a, const Expr &b);

/// The product of two expressions.
Expr operator*(const Expr &a, const Expr &b);

/// The quotient of two expressions.
Expr operator/(const Expr &a, const Expr &b);

/// The negated expression.
Expr operator-(const Expr &a);

/// a^n for an integer n.
Expr pow(const Expr &a, int n);
/// a^p for a real p (an integer p is the power above); a must be positive (nonnegative for p > 0)
/// where it is enclosed.
Expr pow(const Expr &a, double p);
/// The square root, a^(1/2).
Expr sqrt(const Expr &a);

/// The sine of an expression.
Expr sin(const Expr &a);

/// The cosine of an expression.
Expr cos(const Expr &a);

/// The tangent of an expression.
Expr tan(const Expr &a);

/// The exponential of an expression.
Expr exp(const Expr &a);

/// The natural logarithm of an expression.
Expr log(const Expr &a);

/// The arcsine of an expression.
Expr asin(const Expr &a);

/// The arccosine of an expression.
Expr acos(const Expr &a);

/// The arctangent of an expression.
Expr atan(const Expr &a);

/// The hyperbolic sine of an expression.
Expr sinh(const Expr &a);

/// The hyperbolic cosine of an expression.
Expr cosh(const Expr &a);

/// The hyperbolic tangent of an expression.
Expr tanh(const Expr &a);

/// The inverse hyperbolic sine of an expression.
Expr asinh(const Expr &a);

/// The inverse hyperbolic cosine of an expression.
Expr acosh(const Expr &a);

/// The inverse hyperbolic tangent of an expression.
Expr atanh(const Expr &a);

/// Whether two lists describe the same functions: by a proof at tol 0, else by the same trees or
/// the same values at random points; tol is that of the constants and the values.
bool isequal(const std::vector<Expr> &f, const std::vector<Expr> &g, double tol);

/// f with variable i replaced by values[i]; the operations rebuilt, so constants fold again.
Expr substitute(const Expr &f, const std::vector<Expr> &values);

/// Every expression of fs so, a node they share substituted once.
std::vector<Expr> substitute(const std::vector<Expr> &fs, const std::vector<Expr> &values);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
