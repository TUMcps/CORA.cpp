// consistent_time_step - the windows of a formula moved to multiples of a time step
//
// Every bound of a window is moved to a multiple of dt: kept where it is one (up to
// numerics::kStepMultiple), else until and finally shrink to the multiples inside their window,
// release and globally grow to those outside it, and a next by a delay between two multiples
// becomes a globally over both. A formula with a negation over a temporal operator is put into
// negation normal form first. A trace that satisfies the result satisfies the formula. A formula of
// this form can be checked on the sets of a reachable set of step dt. Raises Error::wrong_value for
// a dt that is not positive and finite.
//
// Syntax:
//           psi = phi.consistent_time_step(dt);
//
// Inputs:
//           phi - a formula
//           dt - the time step, positive and finite
//
// Outputs:
//           psi - the formula with every window bound a multiple of dt
//
// See also: sampled_time, stl2rtl

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: specification/@stl/consistentTimeStep.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"
#include "specification/stl/private/priv_scale_time.h"

#include <cmath>
#include <string>

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises if the time step is not positive and finite.
void aux_check_inputs(double dt) {
    if (!(dt > 0 && std::isfinite(dt))) {
        CORA_FAIL(Error::wrong_value,
                  "the time step must be positive and finite, got " + std::to_string(dt));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::consistent_time_step(double dt) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dt);
    }

    // 1. the windows on multiples of dt, kept as times
    return priv_scale_time(*this, dt, dt);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
