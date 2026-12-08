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
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/@stl/globally.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include "specification/stl/private/priv_temporal.h"

#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Stl::globally are wrong.
void aux_check_inputs(const StlInterval &time) {
    if (!(!time.is_empty_object())) {
        CORA_FAIL(Error::wrong_value, std::string("globally: the time window must not be empty"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::globally(const StlInterval &time) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(time);
    }

    // 1. the temporal node of the formula
    return priv_temporal(StlKind::globally, *this, nullptr, time);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
