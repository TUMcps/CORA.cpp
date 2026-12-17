// priv_scale_time - the windows of a formula moved to multiples of a time step
//
// Syntax:
//           Stl psi = priv_scale_time(phi, dt, unit);
//
// Inputs:
//           phi - a formula
//           dt - the time step, positive
//           unit - what one step becomes: 1 (sampled time, the windows count steps) or dt (the
//             windows stay times)
//
// Outputs:
//           psi - the formula with its windows on multiples of dt, times unit
//
// See also: sampled_time, consistent_time_step

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the step shared by sampledTime (aux_scaleTime) and consistentTimeStep

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/specification/stl.h"

namespace cora::specification {

/// The windows of phi on multiples of dt (until and finally shrink, release and globally grow, a
/// next between two multiples becomes a globally over both), counted in units of `unit`.
Stl priv_scale_time(const Stl &phi, double dt, double unit);

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
