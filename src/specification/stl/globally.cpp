// globally - the formula where phi holds at every time of the window
//
// Syntax:
//           Stl res = phi.globally(time);
//
// Inputs:
//           time - the window, not empty
//
// Outputs:
//           res - the formula
//
// See also: stl.h

// Authors:       Claude Sonnet 5.5
// Written:       24-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/globally.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_temporal.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Stl Stl::globally(const StlInterval &time) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(!time.is_empty_object(), Error::wrong_value,
               [] { return std::string("globally: the time window must not be empty"); });
    // end of input checks ---

    return priv_temporal(StlKind::globally, *this, nullptr, time);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
