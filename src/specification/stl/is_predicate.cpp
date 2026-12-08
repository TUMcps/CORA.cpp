// is_predicate - whether a formula is a conjunction of comparisons
//
// A comparison is one; & of two predicates is one; nothing else is.
//
// Syntax:
//           b = phi.is_predicate();
//
// Inputs:
//           phi - a formula
//
// Outputs:
//           b - whether phi is built from comparisons and & only
//
// See also: stl.h, is_linear_predicate

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/isPredicate.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

bool Stl::is_predicate() const {
    // check inputs
    InputChecks checks;

    // 1. a comparison is a predicate
    if (kind() == StlKind::comparison) {
        return true;
    }
    // 2. a conjunction of predicates
    return kind() == StlKind::and_ && lhs().is_predicate() && rhs().is_predicate();
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
