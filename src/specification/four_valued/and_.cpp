// and_ - the conjunction of two four-valued values
//
// True if both are true, false if one is false, inconclusive if one is inconclusive and none is
// false, else unknown: unknown and inconclusive are not ordered. The operator & calls it.
//
// Syntax:
//           FourValued c = and_(a, b);
//
// Inputs:
//           a - a four-valued value
//           b - a four-valued value
//
// Outputs:
//           c - the conjunction
//
// Guarantee: exact
//
// See also: or_, not_

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:and
// CORALean: Specification/FourValued/Operations/And.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of and_ are wrong.
void aux_check_inputs(FourValued a, FourValued b) {
    if (!(a <= FourValued::true_ && b <= FourValued::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operands must be four-valued values"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

FourValued and_(FourValued a, FourValued b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a, b);
    }

    // 1. false_ wins, then inconclusive, then unknown; true_ only for two
    if (a == FourValued::false_ || b == FourValued::false_) {
        return FourValued::false_;
    }
    // 2. inconclusive before unknown, then the common value
    return a == FourValued::inconclusive || b == FourValued::inconclusive ? FourValued::inconclusive
           : a == FourValued::unknown || b == FourValued::unknown         ? FourValued::unknown
                                                                          : FourValued::true_;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
