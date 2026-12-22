// priv_dyn_expr - CORALean's trees (DynExpr) at nearest: derivatives, ranges, domain check
//
// The part of the expressions that CORALean proves sound, on host doubles and rounded to nearest as
// the oracle's nearest run: the tree of an Expr that uses + - * /, negation, integer powers, the
// square root, sin, cos, tan, atan, exp and log (asin, acos, the hyperbolic functions, their
// inverses and other real powers have no tree); its derivative by CORALean's simplification rules;
// its interval extension over a box; and the check that every operation is defined on the box. The
// interval operations are CORALean's, not Range's: sin and cos by the midpoint form, a minimum and a
// maximum that keep a NaN.
//
// Syntax:
//           std::optional<DynExpr> t = priv_dyn_expr(f);
//           DynExpr d = priv_dyn_diff(*t, i);
//           Iv r = priv_dyn_range(d, box, ranges);
//           bool ok = priv_dyn_regular(*t, box, ranges);
//
// Inputs:
//           f - an expression of the states
//           i - the state to derive by
//           box - one interval per state
//           ranges - the ranges already computed over this box, filled by the calls
//
// Outputs:
//           t - the tree; none where f has an operation that CORALean's trees lack
//           d - the derivative
//           r - an interval that holds the values of the tree over the box
//           ok - whether every operation of the tree is certified defined on the box
//
// See also: cora/global/expr.h, sets/level_set/private/priv_tighten_float.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORALean's trees of the dynamics and of the level sets
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprDiff.lean
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEncloseFloat.lean
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprIsRegularCheck.lean
// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"

#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

namespace cora::tensor {

/// The interval [lo, hi] of one coordinate, as CORALean's Interval of dimension 1.
struct Iv {
    double lo = 0, hi = 0;
};

/// The point interval [v, v].
inline Iv priv_point(double v) { return {v, v}; }

/// CORALean's maximum: the sum, so a NaN, where the two do not compare.
double priv_max(double a, double b);
/// CORALean's minimum: the sum, so a NaN, where the two do not compare.
double priv_min(double a, double b);

/// The sum [a.lo + b.lo, a.hi + b.hi].
Iv priv_plus(const Iv &a, const Iv &b);
/// The difference [a.lo - b.hi, a.hi - b.lo].
Iv priv_minus(const Iv &a, const Iv &b);
/// The product: the least and the greatest of the four products.
Iv priv_times(const Iv &a, const Iv &b);
/// The quotient: a times the reciprocal of b.
Iv priv_rdivide(const Iv &a, const Iv &b);
/// The negation [-a.hi, -a.lo].
Iv priv_neg(const Iv &a);
/// The intersection, empty where the lower end lies above the upper one.
Iv priv_meet(const Iv &a, const Iv &b);
/// The power a^k, k >= 0, by repeated multiplication of the bounds.
Iv priv_int_power(const Iv &a, int k);
/// x^k by repeated multiplication from one.
double priv_repeated(double x, int k);

/// One node of a tree; zero and one are the constants the derivative drops.
struct DynNode {
    enum class Op { zero, one, constant, x, add, sub, mul, div, neg, sin, cos, tan, atan, exp, log,
                    sqrt, pow };
    Op op = Op::zero;
    double value = 0;   ///< the constant
    int index = 0;      ///< the state of x, the exponent of pow
    std::shared_ptr<const DynNode> a, b; ///< the operands
};

/// A tree; shared subtrees are one node.
using DynExpr = std::shared_ptr<const DynNode>;

/// The ranges of the nodes over one box.
using DynRanges = std::unordered_map<const DynNode *, Iv>;

/// The tree of f, none where f has an operation that the trees lack.
std::optional<DynExpr> priv_dyn_expr(const Expr &f);

/// The derivative of the tree by the state i.
DynExpr priv_dyn_diff(const DynExpr &e, int i);

/// The interval extension of the tree over the box.
Iv priv_dyn_range(const DynExpr &e, const std::vector<Iv> &box, DynRanges &ranges);

/// Whether every operation of the tree is certified defined on the box.
bool priv_dyn_regular(const DynExpr &e, const std::vector<Iv> &box, DynRanges &ranges);

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
