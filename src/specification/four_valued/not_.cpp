// not_ - the negation of a four-valued value
//
// True and false swap, unknown and inconclusive stay. The operator ~ calls it.
//
// Syntax:
//           FourValued b = not_(a);
//
// Inputs:
//           a - a four-valued value
//
// Outputs:
//           b - the negation
//
// Guarantee: exact
//
// See also: and_, or_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:not
// CORALean: Specification/FourValued/Operations/Not.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of not_ is wrong.
void aux_check_inputs(FourValued a) {
    if (!(a <= FourValued::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operand must be a four-valued value"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

FourValued not_(FourValued a) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a);
    }

    // 1. true_ and false_ swap, the other two stay
    return a == FourValued::true_    ? FourValued::false_
           : a == FourValued::false_ ? FourValued::true_
                                     : a;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
