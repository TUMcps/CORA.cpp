// or_ - the disjunction of two Kleene values
//
// The maximum in the order false_ < unknown < true_: true if one is true, false if both are
// false, else unknown. The operator | calls it.
//
// Syntax:
//           Kleene c = or_(a, b);
//
// Inputs:
//           a - a Kleene value
//           b - a Kleene value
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

// CORA authors: Benedikt Seidl, Florian Lercher
// CORA: specification/kleene.m:or
// CORALean: Specification/Kleene/Operations/Or.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"

#include <algorithm>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of or_ are wrong.
void aux_check_inputs(Kleene a, Kleene b) {
    if (!(a <= Kleene::true_ && b <= Kleene::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operands must be Kleene values"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Kleene or_(Kleene a, Kleene b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a, b);
    }

    // 1. the larger code: true_ wins over unknown, unknown over false_
    return std::max(a, b);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
