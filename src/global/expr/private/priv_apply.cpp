// priv_apply - a helper of the functions of Expr that several files share
//
// See also: priv_apply.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       29-September-2026
// Last update:   24-November-2026
// Reviewed:      ---

// CORA.cpp only: a helper of the C++ class, shared by its files

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "global/expr/private/priv_apply.h"

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "global/expr/private/priv_div.h"
#include "global/expr/private/priv_expr_maker.h"
#include "global/expr/private/priv_interval_function.h"
#include "global/expr/private/priv_node.h"
#include "global/expr/private/priv_pow.h"
#include "global/expr/private/priv_power.h"
#include "global/expr/private/priv_rpow.h"
#include "global/expr/private/priv_tan.h"
#include "global/expr/private/priv_trig.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

using namespace cora::sets;

namespace cora::tensor {


// ===========================================  MAIN  =========================================== //

// On tensors --------------------------------------------------------------------------------------

/// The value of a node from the values of its operands.
Tensor priv_apply(const Expr::Node &n, const Tensor &a, const Tensor &b) {
    switch (n.op) {
    case ExprOp::add:
        return a + b;
    case ExprOp::sub:
        return a - b;
    case ExprOp::mul:
        return a.multiply(b);
    case ExprOp::div:
        return a.divide(b);
    // the unary operations
    case ExprOp::neg:
        return a * -1.0;
    case ExprOp::pow:
        return priv_power(a, n.index);
    case ExprOp::rpow:
        return n.value == 0.5 ? a.sqrt() : a.pow(n.value);
    case ExprOp::sin:
        return a.sin();
    case ExprOp::cos:
        return a.cos();
    case ExprOp::tan:
        return a.tan();
    case ExprOp::exp:
        return a.exp();
    case ExprOp::log:
        return a.log();
    // the inverse trigonometric functions
    case ExprOp::asin:
        return a.asin();
    case ExprOp::acos:
        return a.acos();
    case ExprOp::atan:
        return a.atan();
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return a.sinh();
    case ExprOp::cosh:
        return a.cosh();
    case ExprOp::tanh:
        return a.tanh();
    case ExprOp::asinh:
        return a.asinh();
    case ExprOp::acosh:
        return a.acosh();
    case ExprOp::atanh:
        return a.atanh();
    default:
        break;
    }
    CORA_FAIL(Error::report_to_dev, "cora: an expression node of an unknown operation");
}


// On ranges ---------------------------------------------------------------------------------------

/// The same over boxes.
Range priv_apply(const Expr::Node &n, const Range &a, const Range &b) {
    switch (n.op) {
    case ExprOp::add:
        return a + b;
    case ExprOp::sub:
        return a - b;
    case ExprOp::mul:
        return a * b;
    case ExprOp::div:
        return priv_div(a, b);
    // the unary operations
    case ExprOp::neg:
        return {a.hi * -1.0, a.lo * -1.0};
    case ExprOp::pow:
        return priv_pow(a, n.index);
    case ExprOp::rpow:
        return priv_rpow(a, n.value);
    case ExprOp::sin:
        return priv_trig(a, false);
    case ExprOp::cos:
        return priv_trig(a, true);
    case ExprOp::tan:
        return priv_tan(a);
    case ExprOp::exp:
        return {a.lo.exp(), a.hi.exp()};
    case ExprOp::log:
        return priv_interval_function(&Interval::log, a);
    // the inverse trigonometric functions
    case ExprOp::asin:
        return priv_interval_function(&Interval::asin, a);
    case ExprOp::acos:
        return priv_interval_function(&Interval::acos, a);
    case ExprOp::atan:
        return priv_interval_function(&Interval::atan, a);
    // the hyperbolic functions and their inverses
    case ExprOp::sinh:
        return priv_interval_function(&Interval::sinh, a);
    case ExprOp::cosh:
        return priv_interval_function(&Interval::cosh, a);
    case ExprOp::tanh:
        return priv_interval_function(&Interval::tanh, a);
    case ExprOp::asinh:
        return priv_interval_function(&Interval::asinh, a);
    case ExprOp::acosh:
        return priv_interval_function(&Interval::acosh, a);
    case ExprOp::atanh:
        return priv_interval_function(&Interval::atanh, a);
    default:
        break;
    }
    CORA_FAIL(Error::report_to_dev, "cora: an expression node of an unknown operation");
}

} // namespace cora::tensor

// ---------------------------------------  END OF CODE  ---------------------------------------- //
