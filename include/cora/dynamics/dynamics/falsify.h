// falsify - an initial state and an input that violate a specification, for sampled systems
//
// As falsify of a LinearSys, for the discrete-time linear and the nonlinear systems: the run from a
// state of the initial set with the input u(k) = u_nom(k) + w(k), w in the input set on each of N
// equal intervals of the horizon, must satisfy the specifications at every step. The outputs are
// linearized along a run, so that the least robustness at each step is a linear program; for a
// nonlinear system the programs are solved again about their own solution while the simulated
// robustness falls. N starts at 5 and doubles until the optimum has converged, a violation is
// found or max_time has passed. A violation is confirmed by the simulation of the run alone, with
// its initial state and inputs in their sets; a continuous-time system is simulated by the
// Runge-Kutta method with the step time_step, so it is not a proof.
//
// Syntax:
//           FalsifyResult r = falsify(sys, problem, specs);
//           FalsifyResult r = falsify(sys, problem, specs, options);
//
// Inputs:
//           sys - a LinearSysDT (without disturbance and noise), a NonlinearSysDT, or a
//             NonlinearSys, whose options need time_step
//           problem - initial_set, input_set, t_start, t_final (a multiple of the step) and input
//           specs - the safe and unsafe sets on the output (NonlinearSys: the state)
//           options - algorithm "single_opt", max_time, n_const_inp, time_step
//
// Outputs:
//           r - whether a violation was found, the least robustness at the steps, the intervals of
//             the last grid, and the initial state and the input of every step
//
// See also: cora/dynamics/linear_sys/falsify.h
//
// References: none (the method is a linear program per step)

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@linearSysDT/falsify.m
// CORA: contDynamics/@nonlinearSys/falsify.m
// CORA: contDynamics/@nonlinearSysDT/falsify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/specification/specification.h"

#include <vector>

namespace cora::dynamics {

/// An initial state and an input of a discrete-time linear system that violate the specifications.
FalsifyResult falsify(const LinearSysDT &sys, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {});

/// The same for a discrete-time nonlinear system.
FalsifyResult falsify(const NonlinearSysDT &sys, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {});

/// The same for a continuous-time nonlinear system; options.time_step is required.
FalsifyResult falsify(const NonlinearSys &sys, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {});

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
