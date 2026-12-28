// built_in - the registrations of the library's own algorithms, one function per operation
//
// See also: algorithm_registry.cpp, cora/dynamics/dynamics/algorithms/register_algorithm.h

// Authors:       Claude Opus 5.5
// Written:       09-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its algorithms by the fixed strings of its options.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora::dynamics::detail {
/// Registers the built-in algorithms of LinearSys.reach.
void register_linear_sys_reach();

/// Registers the built-in algorithms of LinearSys.simulate.
void register_linear_sys_simulate();

/// Registers the built-in algorithms of LinearSys.simulate_random.
void register_linear_sys_simulate_random();

/// Registers the built-in algorithms of LinearSys.reach_backward.
void register_linear_sys_reach_backward();

/// Registers the built-in algorithms of LinearSys.verify.
void register_linear_sys_verify();

/// Registers the built-in algorithms of LinearSys.identify.
void register_linear_sys_identify();

/// Registers the built-in algorithms of LinearSysDT.reach.
void register_linear_sys_dt_reach();

/// Registers the built-in algorithms of LinearSysDT.conform.
void register_linear_sys_dt_conform();
/// Registers the built-in algorithms of LinearSysDT.isconform.
void register_linear_sys_dt_isconform();

/// Registers the built-in algorithms of LinearSysDT.observe.
void register_linear_sys_dt_observe();
/// Registers the built-in algorithms of LinearSysDT.identify.
void register_linear_sys_dt_identify();

/// Registers the built-in algorithms of NonlinearSys.reach.
void register_nonlinear_sys_reach();

/// Registers the built-in algorithms of NonlinearSys.simulate.
void register_nonlinear_sys_simulate();

/// Registers the built-in algorithms of NonlinearSys.simulate_random.
void register_nonlinear_sys_simulate_random();

/// Registers the built-in algorithms of NonlinearSys.identify.
void register_nonlinear_sys_identify();

/// Registers the built-in algorithms of NonlinearSysDT.reach.
void register_nonlinear_sys_dt_reach();

/// Registers the built-in algorithms of NonlinearSysDT.conform.
void register_nonlinear_sys_dt_conform();

/// Registers the built-in algorithms of NonlinearSysDT.identify.
void register_nonlinear_sys_dt_identify();

/// Registers the built-in algorithms of LinParamSys.reach.
void register_lin_param_sys_reach();

/// Registers the built-in algorithms of LinProbSys.reach.
void register_lin_prob_sys_reach();

/// Registers the built-in algorithms of NonlinParamSys.reach.
void register_nonlin_param_sys_reach();

/// Registers the built-in algorithms of NonlinearARX.reach.
void register_nonlinear_arx_reach();

/// Registers the built-in algorithms of NonlinearARX.conform.
void register_nonlinear_arx_conform();

/// Registers the built-in algorithms of NonlinearARX.identify.
void register_nonlinear_arx_identify();

/// Registers the built-in algorithms of LinearARX.conform.
void register_linear_arx_conform();

/// Registers the built-in algorithms of LinearARX.identify.
void register_linear_arx_identify();

/// Registers the built-in algorithms of NonlinDASys.reach.
void register_nonlin_das_sys_reach();

/// Registers the built-in algorithms of NonlinDASys.simulate.
void register_nonlin_das_sys_simulate();

/// Registers the built-in algorithms of HybridAutomaton.reach.
void register_hybrid_automaton_reach();

/// Registers the built-in algorithms of HybridAutomaton.identify.
void register_hybrid_automaton_identify();

} // namespace cora::dynamics::detail

// ---------------------------------------  END OF CODE  ---------------------------------------- //
