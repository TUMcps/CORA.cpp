// priv_expr_maker - the type ExprMaker of Expr, which several files use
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
#include "global/directed_rounding.h"
#include "global/expr/private/priv_node.h"

#include <memory>
#include <utility>

namespace cora::tensor {

/// Builds the nodes, and folds constants so that derivatives stay small.
struct ExprMaker {
    static Expr make(ExprOp op, Expr a = Expr(), Expr b = Expr(), double value = 0, int index = 0) {
        return Expr(std::make_shared<const Expr::Node>(
            Expr::Node{op, value, index, std::move(a), std::move(b)}));
    }
    static const Expr::Node &node(const Expr &e) { return *e.node_; }
    static bool is_const(const Expr &e, double v) {
        return e.node_->op == ExprOp::constant && e.node_->value == v;
    }
    static bool is_const(const Expr &e) { return e.node_->op == ExprOp::constant; }
    /// Whether a and b are constants whose sum is a double, so that it folds without rounding.
    static bool adds_exactly(const Expr &a, const Expr &b) {
        const double x = a.node_->value, y = b.node_->value;
        return is_const(a) && is_const(b) && detail::add_up(x, y) == detail::add_down(x, y);
    }
    /// The same for the difference a - b.
    static bool subtracts_exactly(const Expr &a, const Expr &b) {
        const double x = a.node_->value, y = b.node_->value;
        return is_const(a) && is_const(b) && detail::sub_up(x, y) == detail::sub_down(x, y);
    }
    /// The same for the product a b.
    static bool multiplies_exactly(const Expr &a, const Expr &b) {
        const double x = a.node_->value, y = b.node_->value;
        return is_const(a) && is_const(b) && detail::mul_up(x, y) == detail::mul_down(x, y);
    }
};

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
