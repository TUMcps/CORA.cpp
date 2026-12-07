// is_predicate - whether a formula is a conjunction of comparisons
//
// Syntax:
//           bool b = phi.is_predicate();
//
// Inputs:
//           none
//
// Outputs:
//           b - whether it is built from comparisons and & only
//
// See also: stl.h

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
