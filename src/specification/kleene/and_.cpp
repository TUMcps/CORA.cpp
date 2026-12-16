// and_ - the conjunction of two Kleene values
//
// The minimum in the order false_ < unknown < true_: true if both are true, false if one is
// false, else unknown. The operator & calls it.
//
// Syntax:
//           Kleene c = and_(a, b);
//
// Inputs:
//           a - a Kleene value
//           b - a Kleene value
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

// CORA authors: Benedikt Seidl, Florian Lercher
// CORA: specification/kleene.m:and
// CORALean: Specification/Kleene/Operations/And.lean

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

/// Raises if the inputs of and_ are wrong.
void aux_check_inputs(Kleene a, Kleene b) {
    if (!(a <= Kleene::true_ && b <= Kleene::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operands must be Kleene values"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Kleene and_(Kleene a, Kleene b) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a, b);
    }

    // 1. the smaller code: false_ wins over unknown, unknown over true_
    return std::min(a, b);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
