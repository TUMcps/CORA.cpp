// priv_reach_standard_recurrence - the unproven steps of the algorithm "standard"
//
// What alg::Standard runs from a polynomial zonotope, which its proven steps do not take: the
// recurrence of StandardStepper. It warns (Warning::unsound) once, and `proven` of its steps is
// false.
//
// Syntax:
//           Steps<PolyZonotope> steps = priv_standard_recurrence(sys, problem, options);
//
// Inputs:
//           sys - the system
//           problem - the initial set (a polynomial zonotope), the input set if any, the horizon
//           options - the options of the algorithm, on the horizon of the problem
//
// Outputs:
//           steps - the steps of the recurrence
//
// See also: algorithms/standard.cpp, priv_standard_stepper.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   24-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"

namespace cora::dynamics::alg {

/// The recurrence from a polynomial zonotope, which stays one.
Steps<sets::PolyZonotope> priv_standard_recurrence(const LinearSys &sys,
                                                   const ReachProblem<sets::PolyZonotope> &problem,
                                                   const Standard &options);

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
