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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/power.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_node.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of StlExpr::power are wrong.
void aux_check_inputs(double k) {
    if (!(k == std::floor(k) && std::fabs(k) < 1e15)) {
        CORA_FAIL(Error::not_supported, std::string("power: only integer exponents are supported"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

StlExpr StlExpr::power(double k) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k);
    }

    // 1. the power node
    auto node = std::make_shared<StlExpr::Node>();
    // 2. of kind pow
    node->kind = StlExprKind::pow;
    // 3. on this expression
    node->l = node_;
    // 4. with the exponent
    node->exponent = static_cast<int64_t>(k);
    // 5. the power
    return StlExpr(std::shared_ptr<const StlExpr::Node>(node));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
