// apply - an elementary function of an expression of signal temporal logic
//
// The node op(e) of the function op on the expression e, with e as its operand. A comparison of
// such an expression is a nonlinear predicate: model_check_trace and robustness evaluate it with
// the libm function, convert2set gives its level set. Raises Error::wrong_value for a name that is
// not one of the twelve functions.
//
// Syntax:
//           StlExpr y = e.apply(op);
//
// Inputs:
//           e - an expression
//           op - the function:
//             "sin", "cos", "tan"      the circular functions
//             "exp", "sqrt", "log"     the exponential, the square root, the natural logarithm
//             "asin", "acos", "atan"   the inverse circular functions
//             "sinh", "cosh", "tanh"   the hyperbolic functions
//
// Outputs:
//           y - the expression op(e)
//
// See also: power, convert2set

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/nonlinearOperator.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <algorithm>
#include <array>
#include <memory>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The names of the elementary functions.
constexpr std::array<const char *, 12> kFunctions = {
    "sin", "cos", "tan", "exp", "sqrt", "log", "asin", "acos", "atan", "sinh", "cosh", "tanh"};


// Checks ------------------------------------------------------------------------------------------

/// Raises if op is not one of the functions.
void aux_check_inputs(const std::string &op) {
    if (!(std::find(kFunctions.begin(), kFunctions.end(), op) != kFunctions.end())) {
        CORA_FAIL(
            Error::wrong_value,
            "unknown function '" + op +
                "'; give sin, cos, tan, exp, sqrt, log, asin, acos, atan, sinh, cosh or tanh");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::apply(const std::string &op) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(op);
    }

    // 1. the node of the function, named by it
    auto node = std::make_shared<StlExpr::Node>();
    node->kind = StlExprKind::fun;
    node->name = op;
    // 2. on this expression
    node->l = node_;
    // 3. the function of the expression
    return StlExpr(std::shared_ptr<const StlExpr::Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
