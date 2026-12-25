// priv_confirmed - whether the proven reach from a start state shows a violation
//
// The first step end t_k, in the window of a specification (without tolerance), whose set lies
// wholly in violation of it. An unsafe set: every row's upper end over the box of the set is at
// most b; a safe set or invariant: one row's lower end is above b; in exact arithmetic. The steps
// are those of the zonotope reach at tensor order 2 from the point under the constant input u, and
// each needs the plant regular on the box of its set widened by 2^-10. Only a specification with a
// polytope or an interval can be shown violated.
//
// Syntax:
//           std::optional<double> t = priv_confirmed(sys, x0, u, t_final, options, specs);
//
// Inputs:
//           sys - the closed loop
//           start - the start state (n)
//           u - the external input (ne), if the system has any
//           t_final - the horizon
//           options - the options of the reach, as for verify
//           specs - the specifications
//
// Outputs:
//           t - the time of the step end; none if the start shows nothing
//
// See also: priv_falsify, priv_starts, verify.cpp

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA confirms a run by the reach of its start not verifying.
// CORA.cpp: coracpp/neurNetContrSys/falsify

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/tensor/tensor.h"

#include <optional>

namespace cora::dynamics {

/// Whether priv_confirmed can show this specification violated: its set is a polytope with
/// halfspaces or an interval, and it is neither custom nor logic.
bool priv_covered(const TimedSpecification &spec);

/// The time of the first step end at which the reach from `start` violates a specification.
std::optional<double> priv_confirmed(const NeurNetContrSys &sys, const Tensor &start,
                                     const std::optional<Tensor> &u, double t_final,
                                     const ClosedLoopOptions &options,
                                     const TimedSpecifications &specs);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
