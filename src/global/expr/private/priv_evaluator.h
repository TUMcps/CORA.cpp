// priv_evaluator - a helper of the functions of Expr that several files share
//
// See also: priv_evaluator.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp: coracpp/expr/enclose

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "global/expr/private/priv_apply.h"
#include "global/expr/private/priv_constant.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <cmath>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cora::tensor {

/// The value of an expression at the tensors or over the ranges x; `like` gives the constants
/// their shape. A product or quotient with a constant is a scaling, which saves the constant. A
/// node met again (derivatives share their operands) is looked up, not evaluated again.
template <class T>
struct Evaluator {
    const std::vector<T> &x;
    const Tensor &like;
    std::unordered_map<const Expr::Node *, T> memo = {};

    bool rooted = false; ///< a square root was evaluated, whose ends may cross by a rounding

    // scaled end by end; behind a root the ends are ordered (a.lo / sqrt(a.lo) can pass sqrt(a.hi))
    T scaled(const T &a, double s) const {
        const T out = a * s;
        if constexpr (!std::is_same_v<T, Tensor>) {
            if (rooted) {
                return Range(out.lo.minimum(out.hi), out.lo.maximum(out.hi));
            }
        }
        return out;
    }

    T constant(double v) const {
        if constexpr (std::is_same_v<T, Tensor>) {
            return priv_constant(like, v);
        } else {
            return Range(priv_constant(like, v));
        }
    }

    // a constant is made, a node met before is looked up, any other one evaluated
    T operator()(const Expr &e) {
        const Expr::Node &n = ExprMaker::node(e);
        if (n.op == ExprOp::constant) {
            return constant(n.value);
        }
        if (n.op != ExprOp::var) {
            const auto found = memo.find(&n);
            if (found != memo.end()) {
                return found->second;
            }
        }
        T value = node_value(n);
        if (n.op != ExprOp::var) {
            memo.emplace(&n, value);
        }
        return value;
    }

    // a variable is its value; any other node is computed from its operands
    T node_value(const Expr::Node &n) {
        if (n.op == ExprOp::var) {
            if (n.index >= static_cast<int>(x.size())) {
                CORA_FAIL(Error::wrong_value,
                          "the expression uses a variable the point does not have");
            }
            return x[n.index];
        }
        rooted = rooted || n.op == ExprOp::rpow;
        // Products and quotients with a constant scale their other operand.
        const bool binary = n.op == ExprOp::add || n.op == ExprOp::sub || n.op == ExprOp::mul ||
                            n.op == ExprOp::div;
        if (n.op == ExprOp::mul && ExprMaker::is_const(n.b)) {
            return scaled((*this)(n.a), ExprMaker::node(n.b).value);
        }
        if (n.op == ExprOp::mul && ExprMaker::is_const(n.a)) {
            return scaled((*this)(n.b), ExprMaker::node(n.a).value);
        }
        if (n.op == ExprOp::div && ExprMaker::is_const(n.b) && ExprMaker::node(n.b).value != 0) {
            return scaled((*this)(n.a), 1 / ExprMaker::node(n.b).value);
        }
        const T a = (*this)(n.a);
        return priv_apply(n, a, binary ? (*this)(n.b) : a);
    }
};

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
