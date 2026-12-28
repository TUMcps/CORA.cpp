// evaluate - an expression evaluated on zoos
//
// The expression is walked once per subtree; every operation is the one of the zoo, so each member
// keeps its own arithmetic from the variables to the result, and only the final range intersects
// them. A real power other than 1/2 is the image of the range of a Taylor model, without
// dependency.
//
// Syntax:
//           Z = Zoo::evaluate(f, x);
//
// Inputs:
//           f - the expression, on the variables 0, ..., k - 1
//           x - one zoo per variable of f, at least one (Error::wrong_value), of one call of
//             from_interval
//
// Outputs:
//           Z - the zoo that encloses the values of f; Z.interval() is their range
//
// Guarantee: outer
//
// See also: from_interval, interval, Taylm::evaluate

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA applies a function handle to the zoo objects directly

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zoo/zoo.h"
#include "sets/taylm/private/priv_evaluate_range.h"
#include "sets/zoo/private/priv_members.h"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Memo = std::unordered_map<const void *, Zoo>;

/// A real power of an interval.
Interval aux_real_power(const Interval &a, const ExprView &v) { return a.power(v.value); }

/// A real power of a Taylor model: the image of its range.
Taylm aux_real_power(const Taylm &a, const ExprView &v) {
    return priv_evaluate_range(v, a, nullptr);
}

/// The zoo of the subtree e at the zoos x of the variables.
Zoo aux_eval(const Expr &e, const std::vector<Zoo> &x, Memo &memo) {
    if (const auto it = memo.find(e.id()); it != memo.end()) {
        return it->second;
    }
    const ExprView v = e.view();
    const auto of = [&](const Expr &operand) { return aux_eval(operand, x, memo); };
    const Zoo out = [&]() -> Zoo {
        switch (v.op) {
        // the leaves: a number is a multiple of the zoo 1 = 0 x + 1
        case ExprOp::constant:
            return x.front().times(0.0).plus(v.value);
        case ExprOp::var:
            return x[std::size_t(v.index)];
        // the arithmetic
        case ExprOp::add:
            return of(v.a).plus(of(v.b));
        case ExprOp::sub:
            return of(v.a).minus(of(v.b));
        case ExprOp::mul:
            return of(v.a).times(of(v.b));
        case ExprOp::div:
            return of(v.a).rdivide(of(v.b));
        case ExprOp::neg:
            return of(v.a).uminus();
        // the powers: the root has an expansion, other real powers use the range of a model
        case ExprOp::pow:
            return of(v.a).power(v.index);
        case ExprOp::rpow:
            return v.value == 0.5
                       ? of(v.a).sqrt()
                       : priv_each(of(v.a), [&](const auto &a) { return aux_real_power(a, v); });
        default:
            return of(v.a).apply(v.op);
        }
    }();
    memo.emplace(e.id(), out);
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zoo::evaluate are wrong.
void aux_check_inputs(const std::vector<Zoo> &x) {
    if (x.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("at least one zoo is needed"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zoo Zoo::evaluate(const Expr &f, const std::vector<Zoo> &x) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x);
    }

    // 1. the zoos of the subtrees seen so far
    Memo memo;
    // 2. the zoo of the expression
    return aux_eval(f, x, memo);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
