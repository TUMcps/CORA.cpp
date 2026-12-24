// evaluate - an expression evaluated on Taylor models
//
// Sums, differences, products and integer powers are the operations of the models, so a polynomial
// keeps its dependency on the variables. A division by a constant is a product. Any other operation
// (a function such as sin or log, a real power, a negative power, a division by a model) is
// evaluated on the range of its operand: the result is a constant model with that range as its
// remainder, an enclosure that has forgotten the dependency. A subtree that occurs more than once
// is evaluated once. The range of the other operations is priv_evaluate_range's; the certificate of
// this walk covers what the models do themselves (coracpp/taylm/evaluate).
//
// Syntax:
//           T = Taylm::evaluate(f, x);
//
// Inputs:
//           f - the expression, on the variables 0, ..., k - 1
//           x - one model per variable of f, over the same variables (Error::dimension_mismatch
//             otherwise), at least one (Error::wrong_value)
//
// Outputs:
//           T - the model that encloses the range of f
//
// See also: interval, Expr::view

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA applies the function handle of the dynamics to the taylm objects directly
// CORA.cpp: coracpp/taylm/evaluate
// CORALean: ContDynamics/NonlinearSys/Operations/DynExprEvalTaylm.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_evaluate_range.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

using namespace cora::tensor;

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The walk over the tree --------------------------------------------------------------------------

using Memo = std::unordered_map<const void *, Taylm>;

/// The model of the subtree e at the models x of the variables.
Taylm aux_eval(const Expr &e, const std::vector<Taylm> &x, Memo &memo) {
    if (const auto it = memo.find(e.id()); it != memo.end()) {
        return it->second;
    }
    const ExprView v = e.view();
    const int64_t vars = x.front().num_vars();
    const int order = x.front().max_order();
    Taylm out = Taylm::constant(0.0, vars, order);
    // the leaves and the operations of models; the rest uses the range of its operand
    switch (v.op) {
    case ExprOp::constant:
        out = Taylm::constant(v.value, vars, order);
        break;
    case ExprOp::var:
        out = x[std::size_t(v.index)];
        break;
    // sums, differences and products are the operations of the models
    case ExprOp::add:
        out = aux_eval(v.a, x, memo).plus(aux_eval(v.b, x, memo));
        break;
    case ExprOp::sub:
        out = aux_eval(v.a, x, memo).minus(aux_eval(v.b, x, memo));
        break;
    case ExprOp::mul:
        out = aux_eval(v.a, x, memo).times(aux_eval(v.b, x, memo));
        break;
    case ExprOp::neg:
        out = aux_eval(v.a, x, memo).uminus();
        break;
    // a power by repeated products, a negative one by the range of its base
    case ExprOp::pow: {
        // a negative power is a division: only the range of the base is used
        const Taylm base = aux_eval(v.a, x, memo);
        out = v.index >= 0 ? base.power(v.index) : priv_evaluate_range(v, base, nullptr);
        break;
    }
    case ExprOp::div: {
        const Taylm den = aux_eval(v.b, x, memo);
        const auto r = den.bounds();
        // a divisor that is a nonzero constant is a product with its inverse
        if (den.get_coef().size() <= 1 && r[0] == r[1] && r[0] != 0.0) {
            out = aux_eval(v.a, x, memo).times(1.0 / r[0]);
        } else {
            out = priv_evaluate_range(v, aux_eval(v.a, x, memo), &den);
        }
        break;
    }
    default:
        out = priv_evaluate_range(v, aux_eval(v.a, x, memo), nullptr);
        break;
    }
    memo.emplace(e.id(), out);
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::evaluate are wrong.
void aux_check_inputs(const std::vector<Taylm> &x) {
    if (!(!x.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("at least one model is needed"));
    }
    for (const Taylm &t : x) {
        if (!(t.num_vars() == x.front().num_vars())) {
            CORA_FAIL(Error::dimension_mismatch,
                      std::string("the models must range over the same variables"));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The entry ---------------------------------------------------------------------------------------

Taylm Taylm::evaluate(const Expr &f, const std::vector<Taylm> &x) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(x);
    }

    // 1. the models of the subtrees seen so far
    Memo memo;
    // 2. the model of the expression
    return aux_eval(f, x, memo);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
