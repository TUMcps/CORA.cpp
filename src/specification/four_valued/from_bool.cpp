// from_bool - the four-valued value of a Boolean value
//
// true becomes true_, false becomes false_.
//
// Syntax:
//           FourValued v = four_valued::from_bool(b);
//
// Inputs:
//           b - a Boolean value
//
// Outputs:
//           v - true_ or false_
//
// Guarantee: exact
//
// See also: four_valued.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/fourValued.m:fromBool
// CORALean: Specification/FourValued/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/four_valued.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

FourValued four_valued::from_bool(bool b) {
    // check inputs
    InputChecks checks;

    // 1. true_ or false_
    return b ? FourValued::true_ : FourValued::false_;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
