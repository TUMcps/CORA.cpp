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

// ===========================================  MAIN  =========================================== //

CORA_FROM_NUMBERS Taylm priv_evaluate_range(const ExprView &v, const Taylm &a, const Taylm *b) {
    // the operation on fresh variables 0 and 1, enclosed over the operand ranges
    Expr x = Expr::var(0), y = Expr::var(1), e = x;
    switch (v.op) {
    case ExprOp::div:
        e = x / y;
        break;
    // a real power keeps its exponent
    case ExprOp::rpow:
        e = pow(x, v.value);
        break;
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
        e = Expr::function(v.op, x);
        break;
    case ExprOp::pow:
        e = pow(x, v.index);
        break;
    default:
        CORA_FAIL(Error::report_to_dev, "an operation without a range rule");
    }
    // the ranges of the operands, a unary operation repeats the first
    const auto ra = a.bounds();
    const auto rb = b ? b->bounds() : ra;
    std::vector<Range> box = {
        Range(Tensor::from_data({ra[0]}, {1, 1}), Tensor::from_data({ra[1]}, {1, 1})),
        Range(Tensor::from_data({rb[0]}, {1, 1}), Tensor::from_data({rb[1]}, {1, 1}))};
    // powers and square roots by the rules of the Taylor models, not those of Expr::enclose
    Range r = box[0];
    if (v.op == ExprOp::pow) {
        r = cora::detail::power_by_squares(box[0], v.index);
    } else if (v.op == ExprOp::rpow && v.value == 0.5) {
        r = cora::detail::root_of_ends(box[0]);
    } else {
        r = e.enclose(box);
    }
    return Taylm::from_range(r.lo.data()[0], r.hi.data()[0], a.num_vars(), a.max_order());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
