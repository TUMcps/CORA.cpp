// falsify - an initial state and an input that violate a specification, for sampled systems
//
// As falsify of a LinearSys: a run from the initial set with the input u(k) = u_nom(k) + w(k), w in
// the input set on each of N intervals, must satisfy the specifications at every step. A nonlinear
// system is linearized about the last solution while the simulated robustness falls, a
// HybridAutomaton along the locations of a run (a jump takes effect at the next step time), from
// the best of 20 random runs; its specifications are on the states, with one input set for all
// locations. With dynamics = "mix_int" the solver chooses the locations instead, on the encoding
// of N steps whose jumps fall on the steps. A violation is confirmed by simulating the run alone; a
// continuous-time system is integrated by Runge-Kutta with time_step, so it is not a proof.
// "multi_opt", "monte_carlo" and "koopman" are those of the LinearSys; the random ones also take a
// black box.
//
// Syntax:
//           FalsifyResult r = falsify(sys, problem, specs);
//           FalsifyResult r = falsify(sys, problem, specs, options);
//           FalsifyResult r = falsify(HA, problem, specs, options, start_location);
//           FalsifyResult r = falsify(simulate, problem, specs, options);
//
// Inputs:
//           sys - a LinearSysDT (without disturbance and noise), a NonlinearSysDT, or a
//             NonlinearSys, whose options need time_step
//           problem - initial_set, input_set, t_start, t_final (a multiple of the step) and input
//           specs - the safe and unsafe sets on the output (NonlinearSys: the state) and
//             temporal-logic formulas
//           simulate - a black box: x0 and the inputs of equal intervals to the trajectory
//           options - algorithm, max_time, n_const_inp, time_step; optional, default: single_opt
//             (a black box: koopman)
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
// CORA: hybridDynamics/@hybridAutomaton/falsify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/specification/specification.h"

#include <functional>
#include <vector>

namespace cora::dynamics {

/// A simulation as a black box: the trajectory from the state x0 (n) with the inputs u (P, m) on P
/// equal intervals of the horizon, with its times; its outputs y, else its states x.
using FalsifySimulation = std::function<Trajectory(const Tensor &x0, const Tensor &u)>;

/// An initial state and an input of a black box that violate the specifications, by "monte_carlo"
/// or "koopman".
FalsifyResult falsify(const FalsifySimulation &simulate, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {"koopman"});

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

/// An initial state and an input of a hybrid automaton, started in start_location, that violate the
/// specifications on the states; options.time_step is the step of the runs, default 0.01.
FalsifyResult falsify(const HybridAutomaton &HA, const FalsifyProblem &problem,
                      const std::vector<specification::Specification> &specs,
                      const FalsifyOptions &options = {}, int64_t start_location = 0);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
