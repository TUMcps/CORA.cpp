// conjunctive_normal_form - the conjunctive normal form of a formula
//
// Syntax:
//           res = phi.conjunctive_normal_form();
//           res = phi.conjunctive_normal_form(nnf);
//
// Inputs:
//           nnf - StlNnf::given if phi is in negation normal form already; optional
//
// Outputs:
//           res - a conjunction of disjunctions over the non-logic parts
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/conjunctiveNormalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_normal_form.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

Stl Stl::conjunctive_normal_form(StlNnf nnf) const {
    // check inputs
    InputChecks checks;

    // 1. the formula as conjunction of clauses
    return priv_normal_form(*this, StlKind::or_, StlKind::and_, nnf);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
