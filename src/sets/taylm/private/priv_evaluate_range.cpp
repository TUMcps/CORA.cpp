// priv_evaluate_range - an operation of an expression on the ranges of its Taylor models
//
// The fallback of Taylm::evaluate for what is no operation of the models (a function such as sin or
// log, a real or negative power, a division by a model): the operation applied to the ranges of the
// operands, as a constant model with that range as its remainder.
//
// See also: priv_evaluate_range.h, evaluate

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA applies the function handle of the dynamics to the taylm objects directly
// CORA.cpp: coracpp/taylm/evaluate_range

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/taylm/private/priv_evaluate_range.h"
#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/taylm/taylm.h"
#include "global/trig_peaks.h"

#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The operation of the node on the variables 0 and 1.
Expr aux_operation(const ExprView &v) {
    const Expr x = Expr::var(0), y = Expr::var(1);
    switch (v.op) {
    case ExprOp::div:
        return x / y;
    // a real power keeps its exponent
    case ExprOp::rpow:
        return pow(x, v.value);
    // the functions of one operand are the same function of the first operand
    case ExprOp::sin:
    case ExprOp::cos:
    case ExprOp::tan:
    case ExprOp::exp:
    // the logarithm, the inverse and the hyperbolic functions
    case ExprOp::log:
    case ExprOp::asin:
    case ExprOp::acos:
    case ExprOp::atan:
    case ExprOp::sinh:
    case ExprOp::cosh:
    case ExprOp::tanh:
    case ExprOp::asinh:
    case ExprOp::acosh:
    case ExprOp::atanh:
        return Expr::function(v.op, x);
    case ExprOp::pow:
        return pow(x, v.index);
    default:
        CORA_FAIL(Error::report_to_dev, "an operation without a range rule");
    }
}

/// The range of the node's operation over the ranges of its operands: powers and square roots by
/// the rules of the Taylor models, not those of Expr::enclose.
Range aux_range(const ExprView &v, const std::vector<Range> &box) {
    if (v.op == ExprOp::pow) {
        return cora::detail::power_by_squares(box[0], v.index);
    }
    if (v.op == ExprOp::rpow && v.value == 0.5) {
        return cora::detail::root_of_ends(box[0]);
    }
    return aux_operation(v).enclose(box);
}

/// The bounds of T as a range (1, 1).
CORA_FROM_NUMBERS Range aux_bounds(const Taylm &T) {
    const auto r = T.bounds();
    return Range(Tensor::from_data({r[0]}, {1, 1}), Tensor::from_data({r[1]}, {1, 1}));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Taylm priv_evaluate_range(const ExprView &v, const Taylm &a, const Taylm *b) {
    // 1. the ranges of the operands, a unary operation repeats the first
    const std::vector<Range> box = {aux_bounds(a), aux_bounds(b ? *b : a)};
    // 2. the range of the operation over them
    const Range r = aux_range(v, box);
    // 3. a constant model with that range
    return Taylm::from_range(r.lo.data()[0], r.hi.data()[0], a.num_vars(), a.max_order());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
