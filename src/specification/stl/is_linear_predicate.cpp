// is_linear_predicate - whether a formula is a conjunction of linear comparisons
//
// A comparison of two linear expressions is one; & of two linear predicates is one; nothing else
// is.
//
// Syntax:
//           b = phi.is_linear_predicate();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           b - whether phi is built from comparisons of linear expressions and & only
//
// See also: stl.h, is_predicate

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/isLinearPredicate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool Stl::is_linear_predicate() const {
    // check inputs
    InputChecks checks;

    // 1. a comparison: linear sides
    if (kind() == StlKind::comparison) {
        return expr_lhs().is_linear() && expr_rhs().is_linear();
    }
    // 2. a conjunction of linear predicates
    return kind() == StlKind::and_ && lhs().is_linear_predicate() && rhs().is_linear_predicate();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
