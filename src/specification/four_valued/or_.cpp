// or_ - the disjunction of two four-valued values
//
// True if one is true, false if both are false, inconclusive if one is inconclusive and none is
// true, else unknown: the dual of and_. The operator | calls it.
//
// Syntax:
//           FourValued c = or_(a, b);
//
// Inputs:
//           a - a four-valued value
//           b - a four-valued value
//
// Outputs:
//           c - the disjunction
//
// Guarantee: exact
//
// See also: and_, not_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:or
// CORALean: Specification/FourValued/Operations/Or.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of or_ are wrong.
void aux_check_inputs(FourValued a, FourValued b) {
    if (!(a <= FourValued::true_ && b <= FourValued::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operands must be four-valued values"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

FourValued or_(FourValued a, FourValued b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a, b);
    }

    // 1. true_ wins, then inconclusive, then unknown; false_ only for two
    if (a == FourValued::true_ || b == FourValued::true_) {
        return FourValued::true_;
    }
    // 2. inconclusive before unknown, then the common value
    return a == FourValued::inconclusive || b == FourValued::inconclusive ? FourValued::inconclusive
           : a == FourValued::unknown || b == FourValued::unknown         ? FourValued::unknown
                                                                          : FourValued::false_;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
