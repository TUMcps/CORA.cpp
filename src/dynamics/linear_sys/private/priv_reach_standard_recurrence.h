// priv_reach_standard_recurrence - the unproven steps of the algorithm "standard"
//
// What alg::Standard runs where its proven steps do not take the problem (a batch, a gradient,
// single precision, a GPU or a polynomial zonotope): the recurrence of StandardStepper. It warns
// (Warning::unsound) once per kind, and `proven` of its steps is false.
//
// Syntax:
//           Steps<> steps = priv_standard_recurrence(sys, problem, options, obstacle);
//           Steps<PolyZonotope> steps = priv_standard_recurrence(sys, poly_problem, options);
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//           poly_problem - the same with initial_set a polynomial zonotope
//           options - the options of the algorithm, on the horizon of the problem
//           obstacle - what keeps the proven steps from the problem, for the warning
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
// Last update:   ---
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

/// The recurrence from a zonotope, warned about the obstacle.
Steps<> priv_standard_recurrence(const LinearSys &sys, const ReachProblem<> &problem,
                                 const Standard &options, const char *obstacle);

/// The recurrence from a polynomial zonotope, which stays one.
Steps<sets::PolyZonotope> priv_standard_recurrence(const LinearSys &sys,
                                                   const ReachProblem<sets::PolyZonotope> &problem,
                                                   const Standard &options);

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
