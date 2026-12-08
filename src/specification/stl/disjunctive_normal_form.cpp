// disjunctive_normal_form - the disjunctive normal form of a formula
//
// Syntax:
//           res = phi.disjunctive_normal_form();
//           res = phi.disjunctive_normal_form(nnf);
//
// Inputs:
//           nnf - StlNnf::given if phi is in negation normal form already; optional
//
// Outputs:
//           res - a disjunction of conjunctions over the non-logic parts
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/disjunctiveNormalForm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include "specification/stl/private/priv_normal_form.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

Stl Stl::disjunctive_normal_form(StlNnf nnf) const {
    // check inputs
    InputChecks checks;

    // 1. the formula as disjunction of terms
    return priv_normal_form(*this, StlKind::and_, StlKind::or_, nnf);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
