// apply - an elementary function of a zoo
//
// The function of every member by its own arithmetic: the exact image of an interval, the expansion
// of a Taylor model around its constant term with the Lagrange remainder. A model has no expansion
// of asinh, acosh and atanh: there it becomes the image of its range, without dependency. The range
// of every member must lie in the domain of the function (Error::out_of_domain). The functions of
// the class (sin, exp, ...) forward to it.
//
// Syntax:
//           Z = A.apply(op);
//           Z = A.sqrt();
//
// Inputs:
//           A - the argument, a zoo
//           op - the tensor::ExprOp of an elementary function (Error::wrong_value for another one)
//
// Outputs:
//           Z - the function of A, with the methods of A
//
// Guarantee: outer
//
// See also: evaluate, rdivide

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@zoo/zoo.m
// CORA: contSet/@zoo/private/priv_zooComputation.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/taylm/private/priv_evaluate_range.h"
#include "sets/zoo/private/priv_members.h"

#include <map>
#include <string>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The functions that intervals and Taylor models have in common, by their operations.
template <class T>
const std::map<ExprOp, T (T::*)() const> &aux_functions() {
    static const std::map<ExprOp, T (T::*)() const> table = {
        {ExprOp::sin, &T::sin},   {ExprOp::cos, &T::cos},   {ExprOp::tan, &T::tan},
        {ExprOp::exp, &T::exp},   {ExprOp::log, &T::log},   {ExprOp::asin, &T::asin},
        {ExprOp::acos, &T::acos}, {ExprOp::atan, &T::atan}, {ExprOp::sinh, &T::sinh},
        {ExprOp::cosh, &T::cosh}, {ExprOp::tanh, &T::tanh}};
    return table;
}

/// Whether `op` is a function that only an interval has.
bool aux_interval_only(ExprOp op) {
    return op == ExprOp::asinh || op == ExprOp::acosh || op == ExprOp::atanh;
}

/// The function of an interval.
Interval aux_function(const Interval &a, ExprOp op) {
    if (aux_interval_only(op)) {
        return op == ExprOp::asinh ? a.asinh() : op == ExprOp::acosh ? a.acosh() : a.atanh();
    }
    return (a.*aux_functions<Interval>().at(op))();
}

/// The function of a Taylor model; without an expansion, that of its range.
Taylm aux_function(const Taylm &a, ExprOp op) {
    if (aux_interval_only(op)) {
        return priv_evaluate_range(Expr::function(op, Expr::var(0)).view(), a, nullptr);
    }
    return (a.*aux_functions<Taylm>().at(op))();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if `op` is no elementary function.
void aux_check_inputs(ExprOp op) {
    // the operations of two operands, the leaves and the powers have functions of their own
    if (op == ExprOp::constant || op == ExprOp::var || op == ExprOp::add || op == ExprOp::sub ||
        op == ExprOp::mul || op == ExprOp::div || op == ExprOp::neg || op == ExprOp::pow ||
        op == ExprOp::rpow) {
        CORA_FAIL(Error::wrong_value,
                  std::string("op must be an elementary function of one operand, such as sin"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zoo Zoo::apply(tensor::ExprOp op) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(op);
    }

    // 1. the function of every member
    return priv_each(*this, [op](const auto &a) { return aux_function(a, op); });
}

Zoo Zoo::sqrt() const {
    // check inputs
    InputChecks checks;

    // 1. the root of every member
    return priv_each(*this, [](const auto &a) { return a.sqrt(); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
