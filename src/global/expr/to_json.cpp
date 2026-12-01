// to_json - the to_json of Expr
//
// Syntax:
//           res = E.to_json(states, number);
//
// Inputs:
//           states - a int
//           number - a std::function<std::string(double)>
//
// Outputs:
//           res - a std::string
//
// See also: expr

// Authors:       Claude Sonnet 5.5, Tobias Ladner, Claude Opus 5.5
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

std::string Expr::to_json(int states, const std::function<std::string(double)> &number) const {
    const Node &n = *node_;
    const auto one = [&](const char *op, const Expr &a) {
        return std::string("{\"op\":\"") + op + "\",\"args\":[" + a.to_json(states, number) + "]}";
    };
    const auto two = [&](const char *op) {
        return std::string("{\"op\":\"") + op + "\",\"args\":[" + n.a.to_json(states, number) +
               "," + n.b.to_json(states, number) + "]}";
    };
    // a leaf is a constant or a variable, a node an operation on its arguments
    switch (n.op) {
    case ExprOp::constant:
        return "{\"const\":\"" + number(n.value) + "\"}";
    case ExprOp::var:
        return n.index < states ? "{\"x\":" + std::to_string(n.index) + "}"
                                : "{\"u\":" + std::to_string(n.index - states) + "}";
    case ExprOp::add:
        return two("add");
    case ExprOp::sub:
        return two("sub");
    case ExprOp::mul:
        return two("mul");
    case ExprOp::div:
        return two("div");
    case ExprOp::neg:
        return one("neg", n.a);
    // a power takes its integer exponent, a real power only as the square root
    case ExprOp::pow:
        return "{\"op\":\"pow\",\"args\":[" + n.a.to_json(states, number) +
               "],\"exponent\":" + std::to_string(n.index) + "}";
    case ExprOp::rpow:
        if (n.value == 0.5) return one("sqrt", n.a);
        CORA_FAIL(Error::not_supported,
                  "Expr::to_json: the oracle has no real power other than sqrt");
    // the elementary functions have one argument
    case ExprOp::sin:
        return one("sin", n.a);
    case ExprOp::cos:
        return one("cos", n.a);
    case ExprOp::tan:
        return one("tan", n.a);
    case ExprOp::exp:
        return one("exp", n.a);
    case ExprOp::log:
        return one("log", n.a);
    // the inverse trigonometric functions
    case ExprOp::asin:
        return one("asin", n.a);
    case ExprOp::acos:
        return one("acos", n.a);
    case ExprOp::atan:
        return one("atan", n.a);
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return one("sinh", n.a);
    case ExprOp::cosh:
        return one("cosh", n.a);
    case ExprOp::tanh:
        return one("tanh", n.a);
    case ExprOp::asinh:
        return one("asinh", n.a);
    case ExprOp::acosh:
        return one("acosh", n.a);
    case ExprOp::atanh:
        return one("atanh", n.a);
    }
    return {};
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
