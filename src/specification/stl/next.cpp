// next - the formula that holds a given time later (X[a] phi)
//
// Syntax:
//           Stl res = phi.next(a);
//
// Inputs:
//           a - the time, finite and non-negative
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
// CORA: specification/@stl/next.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include "specification/stl/private/priv_temporal.h"

#include <cmath>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Stl::next are wrong.
void aux_check_inputs(double a) {
    if (!(std::isfinite(a) && a >= 0)) {
        CORA_FAIL(Error::wrong_input_in_constructor,
                  std::string("next: the time must be finite and non-negative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::next(double a) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(a);
    }

    // 1. the temporal node of the formula
    return priv_temporal(StlKind::next, *this, nullptr, StlInterval(a));
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
