// to_json - the expression as the JSON of the CORALean oracle
//
// Leaves: {"x":i} for a state i, {"u":j} for an input j (the variables from `states` on, so
// variable states + j), {"const":text} with the text of the number function. A node is
// {"op":name,"args":[...]} with add, sub, mul, div, neg, the elementary functions by their names,
// and {"op":"pow","args":[a], "exponent":n} for an integer power; a real power only as sqrt, any
// other raises Error::not_supported.
//
// Syntax:
//           json = f.to_json(states, number);
//
// Inputs:
//           f - an expression
//           states - the number of states; the variables below are states, the others inputs
//           number - how a constant is written, a function from a number to its text
//
// Outputs:
//           json - the JSON text of the tree
//
// See also: eval, diff

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: a member of Expr, split from expr.cpp

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_node.h"

#include <cmath>
#include <functional>
#include <string>

namespace cora::tensor {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Names -------------------------------------------------------------------------------------------

// The oracle's name of an operation with two arguments; none for the others.
const char *aux_binary_name(ExprOp op) {
    switch (op) {
    case ExprOp::add:
        return "add";
    case ExprOp::sub:
        return "sub";
    case ExprOp::mul:
        return "mul";
    case ExprOp::div:
        return "div";
    default:
        return nullptr;
    }
}

// The oracle's name of an operation with one argument; none for the others.
const char *aux_unary_name(ExprOp op) {
    switch (op) {
    case ExprOp::neg:
        return "neg";
    // the elementary functions
    case ExprOp::sin:
        return "sin";
    case ExprOp::cos:
        return "cos";
    case ExprOp::tan:
        return "tan";
    case ExprOp::exp:
        return "exp";
    case ExprOp::log:
        return "log";
    // the inverse trigonometric functions
    case ExprOp::asin:
        return "asin";
    case ExprOp::acos:
        return "acos";
    case ExprOp::atan:
        return "atan";
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return "sinh";
    case ExprOp::cosh:
        return "cosh";
    case ExprOp::tanh:
        return "tanh";
    case ExprOp::asinh:
        return "asinh";
    case ExprOp::acosh:
        return "acosh";
    case ExprOp::atanh:
        return "atanh";
    default:
        return nullptr;
    }
}


// Nodes -------------------------------------------------------------------------------------------

// A constant or a variable: states first, then the inputs.
std::string aux_leaf_json(ExprOp op, double value, int index, int states,
                          const std::function<std::string(double)> &number) {
    if (op == ExprOp::constant) {
        return "{\"const\":\"" + number(value) + "\"}";
    }
    return index < states ? "{\"x\":" + std::to_string(index) + "}"
                          : "{\"u\":" + std::to_string(index - states) + "}";
}

// A power takes its integer exponent, a real power only as the square root.
std::string aux_power_json(ExprOp op, const Expr &a, double value, int index, int states,
                           const std::function<std::string(double)> &number) {
    if (op == ExprOp::pow) {
        return "{\"op\":\"pow\",\"args\":[" + a.to_json(states, number) +
               "],\"exponent\":" + std::to_string(index) + "}";
    }
    if (value != 0.5) {
        CORA_FAIL(Error::not_supported,
                  "Expr::to_json: the oracle has no real power other than sqrt");
    }
    return "{\"op\":\"sqrt\",\"args\":[" + a.to_json(states, number) + "]}";
}

// An operation on one or two arguments, by the oracle's name of it.
std::string aux_call_json(ExprOp op, const Expr &a, const Expr &b, int states,
                          const std::function<std::string(double)> &number) {
    if (const char *name = aux_binary_name(op)) {
        return std::string("{\"op\":\"") + name + "\",\"args\":[" + a.to_json(states, number) +
               "," + b.to_json(states, number) + "]}";
    }
    if (const char *name = aux_unary_name(op)) {
        return std::string("{\"op\":\"") + name + "\",\"args\":[" + a.to_json(states, number) +
               "]}";
    }
    return {};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string Expr::to_json(int states, const std::function<std::string(double)> &number) const {
    // 1. the node
    const Node &n = *node_;
    // 2. a leaf is a constant or a variable
    if (n.op == ExprOp::constant || n.op == ExprOp::var) {
        return aux_leaf_json(n.op, n.value, n.index, states, number);
    }
    // 3. a power takes an integer exponent
    if (n.op == ExprOp::pow || n.op == ExprOp::rpow) {
        return aux_power_json(n.op, n.a, n.value, n.index, states, number);
    }
    // 4. any other node is an operation on its arguments
    return aux_call_json(n.op, n.a, n.b, states, number);
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
