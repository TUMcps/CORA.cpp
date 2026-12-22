// priv_reach_backward - the backward reachable sets of a linear system at the end time
//
// The sets of the four time-point algorithms (AE and EA, outer and inner) and the helpers they
// share: the support function of the particular solution of an input or a disturbance summed over
// the steps, the sum of its explicit sets, and the check that a set is finite.
//
// Syntax:
//           Set S = priv_reach_backward_ae_timepoint(sys, problem, time_step, taylor_terms, inner);
//           Set S = priv_reach_backward_ea_timepoint(sys, problem, time_step, taylor_terms, inner);
//
// Inputs:
//           sys - a linear system
//           problem - the target set, the input set, the disturbance set and t_final
//           time_step - the step size
//           taylor_terms - the order of the series of the particular solutions
//           inner - the inner approximation, else the outer
//
// Outputs:
//           S - the backward reachable set at -t_final
//
// See also: backward_ae.h, backward_ea.h

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps these in the private folder of linearSys.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <optional>
#include <vector>

namespace cora::dynamics {

/// Raises if the problem does not fit the system: the target, the input and the disturbance
/// sets, t_final against the step, and an invertible A.
void priv_check_backward(const LinearSys &sys, const BackwardProblem &problem, double time_step);

/// The set of AE at -t_final: exists u() forall w(), outer or inner.
sets::Set priv_reach_backward_ae_timepoint(const LinearSys &sys, const BackwardProblem &problem,
                                           double time_step, int taylor_terms, bool inner);

/// The set of EA at -t_final: forall u() exists w(), outer or inner.
sets::Set priv_reach_backward_ea_timepoint(const LinearSys &sys, const BackwardProblem &problem,
                                           double time_step, int taylor_terms, bool inner);

/// The set S; Error::reach_set_explosion if an entry is NaN or infinite (e^{-A t} overflows).
sets::ConZonotope priv_finite_backward(sets::ConZonotope S);

/// The solution of Z over one step, outer (time-varying input) or inner (constant input).
sets::Zonotope priv_backward_solution(const LinearSys &sys, const sets::Zonotope &Z,
                                      double time_step, int taylor_terms, bool inner);

/// The input set in the state space, B U, or none.
std::optional<sets::Zonotope> priv_backward_state_input(const LinearSys &sys,
                                                        const BackwardProblem &problem);

/// The sets of AE over the steps [-t_k, -t_{k-1}]: outer approximations, constrained zonotopes.
std::vector<sets::Set> priv_reach_backward_ae_timeinterval(const LinearSys &sys,
                                                           const BackwardProblem &problem,
                                                           double time_step, int taylor_terms);

/// The sets of EA over the steps [-t_k, -t_{k-1}]: inner approximations, up to the first empty one.
std::vector<sets::Set> priv_reach_backward_ea_timeinterval(const LinearSys &sys,
                                                           const BackwardProblem &problem,
                                                           double time_step, int taylor_terms);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
