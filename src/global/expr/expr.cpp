// expr - the constructors of Expr
//
// The trees of expressions, their derivative, and their evaluation at tensors and over boxes.
//
// Syntax:
//           see expr.h
//
// See also: cora/cont_dynamics/nonlinear_sys/nonlinear_sys.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA derives the dynamics with the symbolic toolbox.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/error.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_node.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cora::tensor {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Function = Expr (*)(const Expr &);

// The functions of one operand by their operation.
std::unordered_map<ExprOp, Function> aux_function_table() {
    return {{ExprOp::sin, [](const Expr &a) { return sin(a); }},
            {ExprOp::cos, [](const Expr &a) { return cos(a); }},
            {ExprOp::tan, [](const Expr &a) { return tan(a); }},
            {ExprOp::exp, [](const Expr &a) { return exp(a); }},
            {ExprOp::log, [](const Expr &a) { return log(a); }},
            // the inverse trigonometric functions
            {ExprOp::asin, [](const Expr &a) { return asin(a); }},
            {ExprOp::acos, [](const Expr &a) { return acos(a); }},
            {ExprOp::atan, [](const Expr &a) { return atan(a); }},
            // the hyperbolic functions and their inverses
            {ExprOp::sinh, [](const Expr &a) { return sinh(a); }},
            {ExprOp::cosh, [](const Expr &a) { return cosh(a); }},
            {ExprOp::tanh, [](const Expr &a) { return tanh(a); }},
            {ExprOp::asinh, [](const Expr &a) { return asinh(a); }},
            {ExprOp::acosh, [](const Expr &a) { return acosh(a); }},
            {ExprOp::atanh, [](const Expr &a) { return atanh(a); }}};
}

} // namespace


// ===========================================  MAIN  =========================================== //

Expr::Expr(double value)
    : node_(std::make_shared<const Node>(Node{ExprOp::constant, value, 0, {}, {}})) {
    // the node is a constant
}

Expr Expr::var(int i) {
    // 1. variables are numbered from 0
    if (i < 0) {
        CORA_FAIL(Error::wrong_value, "cora: the index of a variable is 0, 1, 2, ...");
    }
    // 2. the variable
    return ExprMaker::make(ExprOp::var, Expr(), Expr(), 0, i);
}

Expr Expr::function(ExprOp op, const Expr &a) {
    // 1. the functions of one operand
    static const std::unordered_map<ExprOp, Function> table = aux_function_table();
    // 2. the function of the operation
    const auto found = table.find(op);
    // 3. applied to the operand
    if (found != table.end()) {
        return found->second(a);
    }
    // 4. other operations are no function of one operand
    CORA_FAIL(Error::wrong_value, "Expr::function: the operation is not a function of one operand");
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
