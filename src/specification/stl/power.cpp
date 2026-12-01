// power - the power of an expression with an integer exponent
//
// Syntax:
//           StlExpr y = x.power(2);
//
// Inputs:
//           k - the exponent, an integer
//
// Outputs:
//           y - the power
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/power.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlExpr::power are wrong.
void aux_check_inputs(double k) {
    if (!(k == std::floor(k) && std::fabs(k) < 1e15))
        CORA_FAIL(Error::not_supported, std::string("power: only integer exponents are supported"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::power(double k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(k);

    auto node = std::make_shared<StlExpr::Node>();
    node->kind = StlExprKind::pow;
    node->l = node_;
    node->exponent = static_cast<int64_t>(k);
    return StlExpr(std::shared_ptr<const StlExpr::Node>(node));
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
