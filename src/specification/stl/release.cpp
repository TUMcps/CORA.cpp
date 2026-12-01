// release - the formula where psi holds until phi releases it, within the window
//
// Syntax:
//           Stl res = phi.release(psi, time);
//
// Inputs:
//           other - the formula that is checked after / together with this one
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
// CORA: specification/@stl/release.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

#include "specification/stl/private/priv_temporal.h"

namespace cora {


// ===========================================  MAIN  =========================================== //

Stl Stl::release(const Stl &other, const StlInterval &time) const {
    detail::InputChecks checks; // ---
    CORA_CHECK(!time.is_empty_object(), Error::wrong_value,
               [] { return std::string("release: the time window must not be empty"); });
    // end of input checks ---

    return priv_temporal(StlKind::release, *this, &other, time);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
