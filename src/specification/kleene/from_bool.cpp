// from_bool - the Kleene value of a Boolean value
//
// true becomes true_, false becomes false_.
//
// Syntax:
//           Kleene k = kleene::from_bool(b);
//
// Inputs:
//           b - a Boolean value
//
// Outputs:
//           k - true_ or false_
//
// Guarantee: exact
//
// See also: kleene.h

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl, Florian Lercher
// CORA: specification/kleene.m:fromBool
// CORALean: Specification/Kleene/Operations/Basic.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/specification/kleene.h"

namespace cora::specification {


// ===========================================  MAIN  =========================================== //

Kleene kleene::from_bool(bool b) {
    // check inputs
    InputChecks checks;

    // 1. true_ or false_
    return b ? Kleene::true_ : Kleene::false_;
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
