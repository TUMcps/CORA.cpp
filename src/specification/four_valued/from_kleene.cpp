// from_kleene - the four-valued value of a Kleene value
//
// Each Kleene value becomes the four-valued value of the same name; none becomes inconclusive.
//
// Syntax:
//           FourValued v = from_kleene(k);
//
// Inputs:
//           k - a Kleene value
//
// Outputs:
//           v - false_, unknown or true_
//
// Guarantee: exact
//
// See also: four_valued.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:fromKleene
// CORALean: Specification/FourValued/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/kleene.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of from_kleene is wrong.
void aux_check_inputs(Kleene k) {
    if (!(k <= Kleene::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operand must be a Kleene value"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

FourValued from_kleene(Kleene k) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(k);
    }

    // 1. the value of the same name
    return k == Kleene::true_    ? FourValued::true_
           : k == Kleene::false_ ? FourValued::false_
                                 : FourValued::unknown;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
