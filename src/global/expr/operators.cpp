// operators - the operators of Expr
//
// See also: expr

// CORA.cpp only: the operators forward to the named operations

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

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The sum of two ranges.
Range operator+(const Range &a, const Range &b) { return {a.lo + b.lo, a.hi + b.hi}; }


// ========================================  operator-  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The difference of two ranges.
Range operator-(const Range &a, const Range &b) { return {a.lo - b.hi, a.hi - b.lo}; }


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The product of two ranges.
Range operator*(const Range &a, const Range &b) {
    const Tensor p[4] = {a.lo.multiply(b.lo), a.lo.multiply(b.hi), a.hi.multiply(b.lo),
                         a.hi.multiply(b.hi)};
    return {p[0].minimum(p[1]).minimum(p[2].minimum(p[3])),
            p[0].maximum(p[1]).maximum(p[2].maximum(p[3]))};
}


// ========================================  operator*  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

/// The range scaled by a number.
Range operator*(const Range &a, double s) {
    return s >= 0 ? Range(a.lo * s, a.hi * s) : Range(a.hi * s, a.lo * s);
}


// ========================================  operator+  ======================================= //
// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// Every operation folds constants (0 + x, 1 * x, 2 * 3), which keeps derivatives small.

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
    if (ExprMaker::is_const(a) && ExprMaker::is_const(b)) {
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
