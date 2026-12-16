// not_ - the negation of a Kleene value
//
// True and false swap and unknown stays: the code c becomes 2 - c. The operator ~ calls it.
//
// Syntax:
//           Kleene b = not_(a);
//
// Inputs:
//           a - a Kleene value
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

// CORA authors: Benedikt Seidl, Florian Lercher
// CORA: specification/kleene.m:not
// CORALean: Specification/Kleene/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/kleene.h"

#include <cstdint>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the input of not_ is wrong.
void aux_check_inputs(Kleene a) {
    if (!(a <= Kleene::true_)) {
        CORA_FAIL(Error::wrong_value, std::string("the operand must be a Kleene value"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Kleene not_(Kleene a) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a);
    }

    // 1. the code mirrored at unknown
    return static_cast<Kleene>(2 - static_cast<uint8_t>(a));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
